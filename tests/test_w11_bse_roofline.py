"""Wave 11 BSE & Exciton Bands Roofline unit tests (P0, P1, P2, P4, P5, P6).

Runs locally on CPU (single-device and emulated 2x2 CPU mesh) plus g++ host
validation of P0 ``kconv_outer_cuda_ffi.cc`` planning/routing logic.
"""
from __future__ import annotations

import gc
import inspect
import pathlib
import re
import shutil
import subprocess
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

_REPO = pathlib.Path(__file__).resolve().parents[1]


def _mesh_1x1() -> Mesh:
    """1x1 mesh on the active default backend (CUDA under GPU pytest, CPU under JAX_PLATFORMS=cpu)."""
    devs = np.asarray(jax.devices()[:1]).reshape(1, 1)
    return Mesh(devs, ("x", "y"))


def _maybe_disable_cpu_gemm_ffi(monkeypatch) -> None:
    """Only disable the CPU-only MKL GEMM gate when running without host FFI on CPU."""
    if jax.default_backend() == "cpu":
        monkeypatch.setenv("LORRAX_BANDS_GEMM_FFI", "0")


def _put(arr, sharding):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), sharding)


# ---------------------------------------------------------------------------
# P0: kconv_outer_cuda_ffi.cc unified TR=64 ping-pong + plan_decode_grid
# ---------------------------------------------------------------------------

def test_p0_kconv_outer_unified_source_and_swizzle_invariants():
    """Verify P0 source invariants: single TR=64 kernel, butterfly swap, A100 SMEM fit, 0 bank conflicts."""
    src = (_REPO / "src/ffi/cpp/cufft/kconv_outer_cuda_ffi.cc").read_text(encoding="utf-8")
    assert "kDecodeSrc" in src
    assert "kDecodeRegSrc" not in src, "Duplicate TR=32 kDecodeRegSrc must be deleted"
    assert "pick4_v(" not in src and "pick8_v(" not in src, "Old pick4_v/pick8_v must be replaced"
    assert "butterfly_stage" in src
    assert "decode_bank_dual" in src
    assert "cp_async_cg16" in src
    assert "static_assert(v_swiz_valid()" in src

    # A100 sm_80 opt-in SMEM = 166,912 B; 4^3 f64 staged = 2*64*65*16 + 64*64*8 = 165,888 B (+16 = 165,904 <= 166,912)
    smem2 = 2 * 64 * (64 | 1) * 16
    smemv_f64 = smem2 + 64 * 64 * 8
    assert smemv_f64 == 165_888
    assert smemv_f64 + 16 <= 166_912

    # Exhaustively verify 0 bank conflicts for VRS=NK XOR swizzle across all 33 pow2 shapes (8 < NK <= 64)
    pow2 = [1, 2, 4, 8]
    checked = 0
    for nx in pow2:
        for ny in pow2:
            for nz in pow2:
                nk = nx * ny * nz
                if not (8 < nk <= 64):
                    continue
                checked += 1
                lx, ly, lz = nx.bit_length() - 1, ny.bit_length() - 1, nz.bit_length() - 1
                e_reg = max(nx, ny, nz)
                log_e = e_reg.bit_length() - 1
                log_s = nk.bit_length() - 1 - log_e
                bank_yxz = lz >= ly
                # Map original k bit index (0=kz LSB .. lx+ly+lz-1=kx MSB) into bank_k positions:
                # k = (kx << (ly+lz)) | (ky << lz) | kz
                # bank_k(BANK_YXZ): kz in [lx+ly..), kx in [ly..lx+ly), ky in [0..ly)
                # bank_k(!BANK_YXZ): kz in [lx+ly..), ky in [lx..lx+ly), kx in [0..lx)
                z_bits = list(range(0, lz))
                y_bits = list(range(lz, lz + ly))
                x_bits = list(range(lz + ly, lz + ly + lx))
                if bank_yxz:
                    bseq = y_bits + x_bits + z_bits
                else:
                    bseq = x_bits + y_bits + z_bits
                lane = bseq[:log_s]
                reg = bseq[log_s:]

                def bring(want):
                    # bring want into reg[0..len(want)-1] by swapping with lane positions
                    want_set = set(want)
                    in_lane = [i for i, b in enumerate(lane) if b in want_set]
                    not_want_reg = [i for i, b in enumerate(reg) if b not in want_set]
                    for li, ri in zip(in_lane, not_want_reg):
                        lane[li], reg[ri] = reg[ri], lane[li]

                bring(z_bits)
                bring(y_bits)
                bring(x_bits)
                # Bit 0 of k must ALWAYS sit in lane (never in reg), so v_swiz never touches bit 0!
                assert 0 in lane, f"Shape {(nx, ny, nz)}: k bit 0 not in lane ({lane})"
                ml4 = [b for b in range(4) if b not in lane]
                assert 0 not in ml4
                # Verify 0 bank conflicts on f64 (8B -> 16-word stride = 32 banks = 16 doubles) for all warps!
                bpw = 32 // (1 << log_s)
                s_lane = 1 << log_s
                for w in range(64 // bpw):
                    for e in range(e_reg):
                        banks = set()
                        for l_id in range(32):
                            j = w * bpw + (l_id >> log_s)
                            sl = l_id & (s_lane - 1)
                            lk = 0
                            for p, bp in enumerate(lane):
                                lk |= ((sl >> p) & 1) << bp
                            rk = 0
                            for p, bp in enumerate(reg):
                                rk |= ((e >> p) & 1) << bp
                            sw = 0
                            for i, bp in enumerate(ml4):
                                sw |= ((j >> i) & 1) << bp
                            addr = j * nk + (lk ^ sw ^ rk)
                            # 8-byte double occupies banks (2*addr)%32 and (2*addr+1)%32 -> 16 distinct 64-bit slots
                            banks.add(addr % 16)
                        assert len(banks) == min(16, 32), f"Bank conflict on {(nx, ny, nz)}"
    assert checked == 34


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_p0_plan_decode_grid_host_cpp(tmp_path):
    """Compile and execute exact C++ select_reg_mode + plan_decode_grid from kconv_outer_cuda_ffi.cc."""
    src = (_REPO / "src/ffi/cpp/cufft/kconv_outer_cuda_ffi.cc").read_text(encoding="utf-8")
    m1 = re.search(r"(static bool is_pow2_le8.*?static int select_reg_mode.*?\n\})", src, re.S)
    m2 = re.search(r"(struct DecodePlan \{.*?static DecodePlan plan_decode_grid.*?\n\})", src, re.S)
    assert m1 and m2
    cc = tmp_path / "test_plan.cc"
    exe = tmp_path / "test_plan"
    cc.write_text(
        "#include <algorithm>\n#include <cassert>\n#include <cstdint>\n#include <cstdio>\n"
        + m1.group(1) + "\n" + m2.group(1) + "\n"
        r"""
int main() {
    assert(select_reg_mode(1,1,1) == 1);
    assert(select_reg_mode(2,2,2) == 1);
    assert(select_reg_mode(4,4,4) == 2);
    assert(select_reg_mode(1,4,4) == 2);
    assert(select_reg_mode(8,8,1) == 2);
    assert(select_reg_mode(8,4,2) == 2);
    assert(select_reg_mode(3,3,3) == 0);
    assert(select_reg_mode(6,6,1) == 0);
    assert(select_reg_mode(8,8,2) == 0);

    // Si 4v8c 4^3 bt=16 on A100 (108 SMs, minb=1): zero scratch (ngrp=1), even bt_reg=2 batches!
    auto p16 = plan_decode_grid(32, 32, 16, 108, 64*1*64*16, 64*256*256*16, 40LL<<20, 1, 32, 64*64*8, 64*8*8*16, 1, 2, true);
    assert(p16.ngrp == 1 && p16.t_groups >= 2 && p16.n_chunks >= 1);

    // Si 4v8c na=2 4^3 bt=16: zero scratch, tb_max == 2 (exact bt_reg=2!)
    auto pna2 = plan_decode_grid(64, 32, 16, 108, 64*1*64*16, 64*4*256*256*16, 40LL<<20, 2, 32, 64*64*8, 64*8*8*16, 2, 2, true);
    assert(pna2.ngrp == 1 && (16 + pna2.t_groups - 1) / pna2.t_groups == 2);

    // Haydock bt=3: zero scratch (ngrp=1), t_groups=3
    auto phay = plan_decode_grid(32, 32, 3, 108, 64*1*64*16, 64*256*256*16, 40LL<<20, 1, 32, 64*64*8, 64*8*8*16, 1, 2, true);
    assert(phay.ngrp == 1 && phay.t_groups == 3);

    // Single trial bt=1: splits x-blocks via ngrp > 1 for SM fill
    auto p1 = plan_decode_grid(32, 32, 1, 108, 64*1*64*16, 64*256*256*16, 40LL<<20, 1, 32, 64*64*8, 64*8*8*16, 1, 2, true);
    assert(p1.ngrp >= 2 && p1.t_groups == 1);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cc), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


# ---------------------------------------------------------------------------
# P1: Davidson 20-restart fix in exciton_bands.py
# ---------------------------------------------------------------------------

def test_p1_davidson_m_max_margin_cap_and_margin_lock(monkeypatch):
    """Verify m_max_warm = max(DEFAULT_M_MAX_FACTOR * n_solve, 2*n_solve), margin cap, margin_lock=10.0."""
    from ffi.fft import xla_reference

    _maybe_disable_cpu_gemm_ffi(monkeypatch)
    with xla_reference():
        import importlib
        from bse import exciton_bands as exb
        dav_mod = importlib.import_module("solvers.davidson")

        # 1. _band_solver caps default davidson_margin to min(8, max(4, n_eig)) when not named in deck
        captured = {}

        def _fake_build(*args, **kwargs):
            captured["davidson"] = dict(kwargs["davidson"])
            return lambda *a, **k: None

        monkeypatch.setattr(exb, "build_path_solver_davidson", _fake_build)
        for n_eig, expected_margin in [(2, 4), (4, 4), (6, 6), (8, 8), (12, 8)]:
            args = SimpleNamespace(
                n_eig=n_eig, max_iter=None, davidson_tol_mev=0.01, cert_grade="reference",
                exchange_channel="singlet", full_bse=False, no_plot=True,
                davidson_precond="exact", davidson_olsen=False, davidson_eps_shift=None,
                davidson_margin=8, davidson_margin_tol_mev=None, davidson_m_max=None,
                deck_named=frozenset(),
            )
            exb._band_solver(args, _mesh_1x1(), 2, 2, 2, 4, 4, 4, 4, None)
            assert captured["davidson"]["davidson_margin"] == expected_margin

        # Explicit deck key davidson_margin is honored verbatim even for small n_eig
        args_explicit = SimpleNamespace(
            n_eig=4, max_iter=None, davidson_tol_mev=0.01, cert_grade="reference",
            exchange_channel="singlet", full_bse=False, no_plot=True,
            davidson_precond="exact", davidson_olsen=False, davidson_eps_shift=None,
            davidson_margin=10, davidson_margin_tol_mev=None, davidson_m_max=None,
            deck_named=frozenset({"davidson_margin"}),
        )
        exb._band_solver(args_explicit, _mesh_1x1(), 2, 2, 2, 4, 4, 4, 4, None)
        assert captured["davidson"]["davidson_margin"] == 10

        # 2. _solve_tda_bse_warm passes m_max = 10 * n_solve (not 10 * n_eig!) and margin_lock = 10.0
        dav_calls = []
        real_davidson = dav_mod.davidson

        def _spy_davidson(*args, **kwargs):
            dav_calls.append(dict(kwargs))
            return real_davidson(*args, **kwargs)

        monkeypatch.setattr(dav_mod, "davidson", _spy_davidson)
        mesh = _mesh_1x1()
        nkx, nky, nkz = 2, 2, 2
        nk, nc, nv, nmu = 8, 4, 4, 4
        rng = np.random.default_rng(7)
        eps_v = np.sort(-1.0 - rng.random((nk, nv)), axis=1)
        eps_c = np.sort(1.0 + rng.random((nk, nc)), axis=1)
        psi_c = (rng.standard_normal((nk, nc, 1, nmu)) + 1j * rng.standard_normal((nk, nc, 1, nmu))) * 0.05
        psi_v = (rng.standard_normal((nk, nv, 1, nmu)) + 1j * rng.standard_normal((nk, nv, 1, nmu))) * 0.05
        M = np.einsum("kcsm,kvsm->kcvm", np.conj(psi_c), psi_v)
        V_q0 = np.eye(nmu, dtype=np.complex128) * 0.02
        W_R = np.zeros((nmu, nmu, nkx, nky, nkz), dtype=np.float64)
        W_R[np.arange(nmu), np.arange(nmu), 0, 0, 0] = 0.05

        payload = dict(
            nkx=nkx, nky=nky, nkz=nkz, n_cond=nc, n_val=nv, n_cond_pad=nc, n_val_pad=nv,
            psi_c_X=_put(psi_c, NamedSharding(mesh, P(None, None, None, "x"))),
            psi_c_Y=_put(psi_c, NamedSharding(mesh, P(None, None, None, "y"))),
            psi_v_X=_put(psi_v, NamedSharding(mesh, P(None, None, None, "x"))),
            psi_v_Y=_put(psi_v, NamedSharding(mesh, P(None, None, None, "y"))),
            eps_c=_put(eps_c, NamedSharding(mesh, P())),
            eps_v=_put(eps_v, NamedSharding(mesh, P())),
            W_R=_put(W_R, NamedSharding(mesh, P("x", "y", None, None, None))),
            _W_q0_for_precond=_put(W_R[:, :, 0, 0, 0].astype(np.complex128), NamedSharding(mesh, P("x", "y"))),
            V_q0=_put(V_q0, NamedSharding(mesh, P("x", "y"))),
            M=_put(M, NamedSharding(mesh, P(None, "x", "y", None))),
            q0_head_ry=0.0,
        )
        evs, _, n_iter = exb._solve_tda_bse_warm(
            payload, mesh, n_eig=4, max_iter=100, davidson_tol_Ry=1e-7,
            davidson_plan_key="test_p1", davidson_n_random_init=2,
        )
        assert len(dav_calls) == 1
        assert dav_calls[0]["n_eig"] == 8                     # 4 + default min(8, max(4, 4)) = 8
        assert dav_calls[0]["n_converge"] == 4
        assert dav_calls[0]["m_max"] == min(dav_mod.DEFAULT_M_MAX_FACTOR * 8, nc * nv * nk)
        assert dav_calls[0]["margin_lock"] == pytest.approx(10.0)
        assert n_iter < 20
        assert np.all(np.isfinite(np.asarray(evs)))


# ---------------------------------------------------------------------------
# P2: Exact on-grid Q+k torus bypass + gauge invariance <= 1e-12 eV
# ---------------------------------------------------------------------------

def test_p2_ongrid_torus_bypass_and_gauge_invariance(monkeypatch):
    """Verify exact on-grid torus map, sharded stack building, off-grid refusal, and <= 1e-12 eV gauge invariance."""
    from ffi.fft import xla_reference

    _maybe_disable_cpu_gemm_ffi(monkeypatch)
    with xla_reference():
        from bse import exciton_bands as exb
        from bse.bse_stack_matvec import build_bse_stack_matvec
        from common.units import RYD_TO_EV

        nkx, nky, nkz = 2, 2, 2
        nk = nkx * nky * nkz
        # On-grid Q path including negative/wrapped points and 1e-10 numerical jitter
        Q_on = np.array([
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5 + 1e-10, 0.5, 0.5 - 1e-10],
            [1.0, 0.0, 0.5],
        ], dtype=np.float64)
        torus = exb._ongrid_q_torus_map(Q_on, nkx, nky, nkz, tol=1e-8)
        assert torus is not None and torus.shape == (5, nk) and torus.dtype == np.int32
        assert np.array_equal(torus[0], np.arange(nk, dtype=np.int32))
        # Every row is a valid bijection on [0, nk)
        for row in torus:
            assert np.array_equal(np.sort(row), np.arange(nk, dtype=np.int32))

        # Any off-grid point disables the bypass
        Q_off = np.vstack([Q_on, [[0.25, 0.0, 0.0]]])
        assert exb._ongrid_q_torus_map(Q_off, nkx, nky, nkz, tol=1e-8) is None

        # Sharded stack build (both TDA and full_bse) + exact H_Q eigenvalue gauge invariance (spinor ns=2!)
        mesh = _mesh_1x1()
        nc, nv, ns, nmu = 2, 2, 2, 4
        rng = np.random.default_rng(123)
        eps_v = np.sort(-0.8 - 0.3 * rng.random((nk, nv)), axis=1)
        eps_c = np.sort(0.9 + 0.3 * rng.random((nk, nc)), axis=1)
        psi_c = (rng.standard_normal((nk, nc, ns, nmu)) + 1j * rng.standard_normal((nk, nc, ns, nmu))) * 0.2
        psi_v = (rng.standard_normal((nk, nv, ns, nmu)) + 1j * rng.standard_normal((nk, nv, ns, nmu))) * 0.2
        # Hermitian V_q and physically symmetric real W_R: W_R[M, N, R] = W_R[N, M, -R]
        A_v = rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))
        V_q = 0.05 * (A_v + A_v.conj().T)
        W_raw = 0.04 * rng.standard_normal((nmu, nmu, nkx, nky, nkz))
        W_R = np.empty_like(W_raw)
        for ix in range(nkx):
            for iy in range(nky):
                for iz in range(nkz):
                    W_R[:, :, ix, iy, iz] = 0.5 * (
                        W_raw[:, :, ix, iy, iz]
                        + W_raw[:, :, (-ix) % nkx, (-iy) % nky, (-iz) % nkz].T
                    )

        data = dict(
            psi_c_X=_put(psi_c, NamedSharding(mesh, P(None, None, None, "x"))),
            psi_c_Y=_put(psi_c, NamedSharding(mesh, P(None, None, None, "y"))),
            psi_v_X=_put(psi_v, NamedSharding(mesh, P(None, None, None, "x"))),
            psi_v_Y=_put(psi_v, NamedSharding(mesh, P(None, None, None, "y"))),
            eps_c=_put(eps_c, NamedSharding(mesh, P())),
            eps_v=_put(eps_v, NamedSharding(mesh, P())),
            q0_head_ry=0.0,
        )
        cX, cY, ecQ, partner_tda = exb._build_ongrid_q_stacks(data, torus, mesh, full_bse=False)
        assert partner_tda is None
        assert cX.shape == (5, nk, nc, ns, nmu) and cX.sharding.spec == P(None, None, None, None, "x")
        assert cY.shape == (5, nk, nc, ns, nmu) and cY.sharding.spec == P(None, None, None, None, "y")
        assert ecQ.shape == (5, nk, nc) and ecQ.sharding.spec == P()

        _, _, _, partner_full = exb._build_ongrid_q_stacks(data, torus, mesh, full_bse=True)
        assert partner_full is not None
        assert partner_full["psi_vQ_X"].shape == (5, nk, nv, ns, nmu)
        assert partner_full["eps_vQ"].shape == (5, nk, nv)

        # Compare H_Q eigenvalues from on-grid torus bypass vs gauge-rotated conduction states
        # (independent random per-k phase e^{i theta_{c,k}}, mimicking htransform's arbitrary eigenphase)
        phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(nk, nc)))
        psi_c_rot = psi_c * phases[:, :, None, None]
        data_rot = dict(
            data,
            psi_c_X=_put(psi_c_rot, NamedSharding(mesh, P(None, None, None, "x"))),
            psi_c_Y=_put(psi_c_rot, NamedSharding(mesh, P(None, None, None, "y"))),
        )
        cX_rot, cY_rot, ecQ_rot, _ = exb._build_ongrid_q_stacks(data_rot, torus, mesh, full_bse=False)

        matvec = build_bse_stack_matvec(mesh, nkx, nky, nkz, kernel="bse", exchange_channel="singlet")
        W_R_dev = _put(W_R, NamedSharding(mesh, P("x", "y", None, None, None)))
        V_dev = _put(V_q, NamedSharding(mesh, P("x", "y")))
        n_tot = nc * nv * nk
        eye_X = _put(np.eye(n_tot, dtype=np.complex128).reshape(n_tot, nc, nv, nk),
                     NamedSharding(mesh, P(None, "x", "y", None)))

        def _dense_eigs(c_x, c_y, e_c):
            M_q = np.einsum("kcsm,kvsm->kcvm", np.conj(np.asarray(c_x)), psi_v)
            M_dev = _put(M_q, NamedSharding(mesh, P(None, "x", "y", None)))
            H_cols = np.asarray(matvec(
                eye_X, c_x, c_y, data["psi_v_X"], data["psi_v_Y"],
                e_c, data["eps_v"], W_R_dev, V_dev, M_dev,
            )).reshape(n_tot, n_tot).T
            assert np.max(np.abs(H_cols - H_cols.conj().T)) < 1e-12
            return np.linalg.eigvalsh(H_cols) * RYD_TO_EV

        for iQ in range(Q_on.shape[0]):
            ev_bypass = _dense_eigs(cX[iQ], cY[iQ], ecQ[iQ])
            ev_rot = _dense_eigs(cX_rot[iQ], cY_rot[iQ], ecQ_rot[iQ])
            diff_ev = float(np.max(np.abs(ev_bypass - ev_rot)))
            assert diff_ev <= 1e-12, f"Q#{iQ} gauge diff {diff_ev:.3e} eV > 1e-12 eV"


# ---------------------------------------------------------------------------
# P4: Matplotlib pre-warm & no tight_layout in exciton_bands.py
# ---------------------------------------------------------------------------

def test_p4_matplotlib_prewarm_and_fixed_margins(monkeypatch):
    """Verify _start_mpl_preimport warms font/mathtext/Agg and tight_layout is removed."""
    from ffi.fft import xla_reference

    _maybe_disable_cpu_gemm_ffi(monkeypatch)
    with xla_reference():
        from bse import exciton_bands as exb

        src = (_REPO / "src/bse/exciton_bands.py").read_text(encoding="utf-8")
        assert "fig.tight_layout()" not in src

        # Reset state and verify pre-warm thread finishes cleanly
        exb._MPL_STATE.update(thread=None, plt=None, err=None)
        exb._start_mpl_preimport()
        plt = exb._get_pyplot()
        assert plt is not None
        assert exb._MPL_STATE["err"] is None
        import matplotlib
        assert matplotlib.get_backend().lower() == "agg"


# ---------------------------------------------------------------------------
# P5: Vectorized write_bgw_eigenvalues_noeh + dipole micro-JITs + _BseApplier weakref
# ---------------------------------------------------------------------------

def test_p5_fortran_e_vectorized_bit_exact():
    """Verify _fortran_e16_8_bytes matches fortran_e(x, 16, 8) bit-for-bit on 10k+ edge values."""
    from bse.absorption_common import _fortran_e16_8_bytes, fortran_e

    rng = np.random.default_rng(99)
    mant = rng.uniform(-10.0, 10.0, size=8000)
    exps = rng.integers(-110, 110, size=8000)
    vals = mant * (10.0 ** exps.astype(np.float64))
    edges = np.array([
        0.0, -0.0, 1.0, -1.0, 0.1, -0.1, 0.999999999, -0.999999999,
        9.99999999, -9.99999999, 9.99999999e-1, 9.99999999e97, -9.99999999e97,
        1e-99, -1e-99, 1e-98, 1e-100, -1e-100, 1e-101, 1e-308, 5e-324,
        1e98, 1e99, -1e99, 1e100, -1e100, 1e308,
        np.nan, np.inf, -np.inf,
    ], dtype=np.float64)
    all_vals = np.concatenate([edges, vals])
    vec_bytes = _fortran_e16_8_bytes(all_vals)
    assert vec_bytes.shape == (all_vals.size, 16)
    got = [bytes(row).decode("ascii") for row in vec_bytes]
    ref = [fortran_e(v, 16, 8) for v in all_vals]
    assert got == ref


def test_p5_write_bgw_eigenvalues_noeh_bit_exact_and_single_gather(tmp_path, monkeypatch):
    """Verify write_bgw_eigenvalues_noeh + bgw_noeh_lines match scalar reference bit-for-bit and gather once."""
    from bse import absorption_common as ac

    rng = np.random.default_rng(314)
    nk, nc, nv = 8, 5, 4
    ec = rng.uniform(1.0, 6.0, size=(nk, nc))
    ev = rng.uniform(-5.0, -0.1, size=(nk, nv))
    d_alpha = (rng.standard_normal((3, nk, nc, nv)) + 1j * rng.standard_normal((3, nk, nc, nv))) * 0.7
    # Inject tricky values (0.0, -0.0, extreme exponent)
    d_alpha[0, 0, 0, 0] = 0.0 + 0.0j
    d_alpha[1, 0, 1, 1] = -0.0 - 1e-102j
    d_alpha[2, 1, 2, 2] = 1e99 + 9.99999999e-1j

    def _scalar_ref_text(pol_d):
        lines = ac._noeh_header(nk, nc, nv, 1, 2, 250.5)
        for ik in range(nk):
            for ic in range(nc):
                for iv in range(nv):
                    lines.append(ac._noeh_record(ik, ic, iv, ec[ik, ic], ev[ik, nv - 1 - iv],
                                                 pol_d[ik, ic, nv - 1 - iv]))
        return "\n".join(lines) + "\n"

    # 1. bgw_noeh_lines bit-exact check
    for p in range(3):
        got_lines = ac.bgw_noeh_lines(ec, ev, d_alpha[p], n_spin=1, n_spinor=2, vol_supercell=250.5)
        assert "\n".join(got_lines) + "\n" == _scalar_ref_text(d_alpha[p])

    # 2. write_bgw_eigenvalues_noeh on sharded JAX array: 1 single gather call + bit-exact output!
    mesh = _mesh_1x1()
    d_jax = _put(d_alpha, NamedSharding(mesh, P(None, None, "x", "y")))
    from common import collectives
    gather_calls = []
    orig_gather = collectives.gather_to_host

    def _spy_gather(x):
        gather_calls.append(tuple(x.shape))
        return orig_gather(x)

    monkeypatch.setattr(collectives, "gather_to_host", _spy_gather)
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    paths = ac.write_bgw_eigenvalues_noeh(
        single_dir, ec, ev, d_jax, n_spin=1, n_spinor=2, vol_supercell=250.5)
    assert len(gather_calls) == 1, f"Expected 1 gather for {nk*nc*nv} <= 262144, got {len(gather_calls)}"
    assert len(paths) == 3
    d_proj_jax = np.asarray(ac.project_dipoles(d_jax, np.eye(3)))
    for p, path in enumerate(paths):
        assert pathlib.Path(path).read_text(encoding="ascii") == _scalar_ref_text(d_proj_jax[p])

    # 3. Verify chunking boundary works bit-identically when n_trans > chunk (and NumPy -0.0 preservation)
    monkeypatch.setattr(ac, "_NOEH_CHUNK_TRANS", 37)
    gather_calls.clear()
    chunked_dir = tmp_path / "chunked"
    chunked_dir.mkdir()
    paths_chunked = ac.write_bgw_eigenvalues_noeh(
        chunked_dir, ec, ev, d_jax, n_spin=1, n_spinor=2, vol_supercell=250.5)
    assert len(gather_calls) == -(-(nk * nc * nv) // 37)
    for p, path in enumerate(paths_chunked):
        assert pathlib.Path(path).read_text(encoding="ascii") == _scalar_ref_text(d_proj_jax[p])

    np_dir = tmp_path / "numpy_noeh"
    np_dir.mkdir()
    d_proj_np = np.asarray(ac.project_dipoles(d_alpha, np.eye(3)))
    paths_np = ac.write_bgw_eigenvalues_noeh(
        np_dir, ec, ev, d_alpha, n_spin=1, n_spinor=2, vol_supercell=250.5)
    for p, path in enumerate(paths_np):
        assert pathlib.Path(path).read_text(encoding="ascii") == _scalar_ref_text(d_proj_np[p])


def test_p5_dipole_micro_jits_and_bse_applier_weakref():
    """Verify fast-path exciton_dipoles_distributed / build_dipole_vector_bse and _BseApplier weakref."""
    from bse.absorption_common import (build_dipole_vector_bse, exciton_dipole_projections,
                                       exciton_dipoles_distributed)
    from bse.bse_stack_matvec import _BseApplier

    mesh = _mesh_1x1()
    rng = np.random.default_rng(55)
    d_alpha = rng.standard_normal((3, 8, 4, 4)) + 1j * rng.standard_normal((3, 8, 4, 4))
    d_jax = _put(d_alpha, NamedSharding(mesh, P(None, None, "x", "y")))
    # No-op pad fast path (pad_c == pad_v == 0) + padded path
    d_bse0 = build_dipole_vector_bse(d_jax, n_cond_pad=4, n_val_pad=4)
    np.testing.assert_allclose(np.asarray(d_bse0), d_alpha.transpose(0, 2, 3, 1), atol=1e-14)
    d_bse1 = build_dipole_vector_bse(d_jax, n_cond_pad=6, n_val_pad=5)
    assert d_bse1.shape == (3, 6, 5, 8)
    np.testing.assert_allclose(np.asarray(d_bse1)[:, :4, :4, :], d_alpha.transpose(0, 2, 3, 1), atol=1e-14)

    # Single-block fast path in exciton_dipoles_distributed (TDA & paired full-BSE)
    A = rng.standard_normal((5, 1, 4, 4, 8)) + 1j * rng.standard_normal((5, 1, 4, 4, 8))
    A_dev = _put(A, NamedSharding(mesh, P(None, None, "x", "y", None)))
    got_tda = exciton_dipoles_distributed(A_dev, d_bse0, n_states=3)
    ref_tda = exciton_dipole_projections(A[:3, 0], np.asarray(d_bse0))
    np.testing.assert_allclose(got_tda, ref_tda, atol=1e-13)

    XY = rng.standard_normal((4, 2, 4, 4, 8)) + 1j * rng.standard_normal((4, 2, 4, 4, 8))
    XY_dev = _put(XY, NamedSharding(mesh, P(None, None, "x", "y", None)))
    got_full = exciton_dipoles_distributed(XY_dev, d_bse0, n_states=4)
    ref_full = exciton_dipole_projections(XY[:, 0], np.asarray(d_bse0), Y=XY[:, 1])
    np.testing.assert_allclose(got_full, ref_full, atol=1e-13)

    # _BseApplier weakref releases _cached_w_eff when caller drops W_R, and handles complex W_R cleanly
    seen = []
    applier = _BseApplier(lambda w: (seen.append(w.dtype), w)[1], mesh, w_arg_idx=0)
    W_real_c128 = _put(np.ones((4, 4, 2, 2, 2), dtype=np.complex128),
                       NamedSharding(mesh, P("x", "y", None, None, None)))
    out1 = applier(W_real_c128)
    assert out1.dtype == jnp.float64
    assert applier._cached_w_eff is out1
    # Repeated call hits cache
    out2 = applier(W_real_c128)
    assert out2 is out1
    # Dropping W_real_c128 triggers weakref finalizer and clears _cached_w_eff!
    del W_real_c128, out1, out2
    gc.collect()
    assert applier._cached_w_eff is None

    # Genuinely complex W_R stays complex128 across repeated calls (no None return bug)
    W_cplx = _put(np.ones((4, 4, 2, 2, 2), dtype=np.complex128) * (1.0 + 0.5j),
                  NamedSharding(mesh, P("x", "y", None, None, None)))
    c1 = applier(W_cplx)
    c2 = applier(W_cplx)
    assert c1 is W_cplx and c2 is W_cplx


# ---------------------------------------------------------------------------
# P6: bse.load sym forwarding + _unfold_face_program cache + single-open metadata
# ---------------------------------------------------------------------------

def test_p6_unfold_cache_and_sym_header_forwarding(tmp_path, monkeypatch):
    """Verify _unfold_face_program caches, read_metadata carries consolidated receipts, and sym/header forward."""
    from file_io import restart_bundle as rb
    from bse import bse_loading
    from symmetry_maps import unfold_wavefunction_local

    # 1. _unfold_face_program matches unfold_wavefunction_local and hits lru_cache on repeat
    mesh = _mesh_1x1()
    rb._unfold_face_program.cache_clear()
    rng = np.random.default_rng(17)
    n_par, n_full, nb, ns, nmu = 2, 4, 3, 2, 4
    psi_par = rng.standard_normal((n_par, nb, ns, nmu)) + 1j * rng.standard_normal((n_par, nb, ns, nmu))
    irr_idx = np.array([0, 1, 0, 1], dtype=np.int32)
    sym_idx = np.array([0, 0, 1, 1], dtype=np.int32)
    k_irr = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    local_perm = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int32)
    L_table = np.zeros((2, nmu, 3), dtype=np.float64)
    L_table[1, :, 0] = 1.0
    spin_action = np.broadcast_to(np.eye(ns, dtype=np.complex128), (n_full, ns, ns)).copy()

    psi_dev = _put(psi_par, NamedSharding(mesh, P(None, None, None, "x")))
    rep = NamedSharding(mesh, P())
    t_args = tuple(_put(x, rep) for x in (irr_idx, sym_idx, k_irr, local_perm, L_table, spin_action))

    fn1 = rb._unfold_face_program(mesh, psi_dev.shape, str(psi_dev.dtype), 1)
    fn2 = rb._unfold_face_program(mesh, psi_dev.shape, str(psi_dev.dtype), 1)
    assert fn1 is fn2
    assert rb._unfold_face_program.cache_info().hits == 1

    got = np.asarray(fn1(psi_dev, *t_args))
    ref = np.asarray(unfold_wavefunction_local(
        psi_par, irr_idx=irr_idx, sym_idx=sym_idx, k_irr_frac=k_irr,
        local_perm=local_perm, L_table=L_table, spin_action_full=spin_action,
        n_sym_spatial=1, spin_axis=2, mu_axis=3, mesh_axis=None))
    np.testing.assert_allclose(got, ref, atol=1e-14)

    # 2. read_metadata includes consolidated family_dtypes, gw_compute_mode, w0_provenance, window_receipt
    def _write_min_v3(path, *, mode="cohsex"):
        with h5py.File(path, "w") as f:
            f.create_dataset("restart_format_version", data=np.int64(3))
            f.attrs["gw_compute_mode"] = mode
            f.attrs["centroids_charge_md5"] = "abc123"
            f.create_dataset("enk_full", data=np.array([[-0.5, 0.5]], dtype=np.float64))
            f.create_dataset("kgrid", data=np.array([1, 1, 1], dtype=np.int64))
            f.create_dataset("psi_parent_k_rows", data=np.array([0], dtype=np.int64))
            f.create_dataset("band_window", data=np.array([0, 0, 1, 2, 2], dtype=np.int64))
            f.create_dataset("band_window_carrier", data=np.array([0, 0, 1, 2, 2], dtype=np.int64))
            f.create_dataset("band_window_split", data=np.array([2, 2], dtype=np.int64))
            f.create_dataset("band_window_schema", data=np.int64(rb.BAND_WINDOW_SCHEMA_VERSION))
            f.create_dataset("n_rmu_logical", data=np.int64(2))
            f.create_dataset("psi_parent_y", data=np.ones((1, 2, 1, 2), dtype=np.complex128))
            if mode != "mpa":
                w0 = f.create_dataset("W0_qmunu", data=np.ones((1, 2, 2), dtype=np.complex128))
                w0.attrs["W0_ready"] = True

    h5_path = tmp_path / "restart.h5"
    _write_min_v3(h5_path, mode="cohsex")
    meta = rb.read_metadata(str(h5_path))
    assert meta["gw_compute_mode"] == "cohsex"
    assert meta["family_dtypes"]["charge"] == np.dtype(np.complex128)
    assert meta["window_receipt"]["stored_mu"] == 2
    assert "w0_provenance" in meta

    # Verify signatures accept sym & header cleanly (before monkeypatching)
    for fn in (rb.unfold_parent_faces, rb.read_wavefunctions, rb.read_bse_payload):
        sig = inspect.signature(fn)
        assert "sym" in sig.parameters and "header" in sig.parameters

    # 3. load_bse_data_from_restart_sharded forwards sym=sym & header into read_bse_payload with 1 metadata open
    seen_payload_kwargs = {}
    sentinel_sym = object()
    v_dev = _put(np.eye(2, dtype=np.complex128), NamedSharding(mesh, P("x", "y")))
    w_dev = _put(np.ones((2, 2, 1, 1, 1), dtype=np.complex128),
                 NamedSharding(mesh, P("x", "y", None, None, None)))
    p_dev = _put(np.ones((1, 1, 1, 2), dtype=np.complex128),
                 NamedSharding(mesh, P(None, None, None, "x")))

    def _spy_read_bse_payload(*args, **kwargs):
        seen_payload_kwargs.update(kwargs)
        return p_dev, p_dev, v_dev, w_dev, None

    monkeypatch.setattr(rb, "read_bse_payload", _spy_read_bse_payload)
    # Also spy on open_h5_settled to prove ONLY 1 HDF5 open happens during metadata/MPA phase!
    open_calls = []
    orig_open = rb.open_h5_settled

    def _spy_open(path, mode="r", **kw):
        open_calls.append(str(path))
        return orig_open(path, mode, **kw)

    monkeypatch.setattr(rb, "open_h5_settled", _spy_open)
    bse_loading.load_bse_data_from_restart_sharded(
        str(h5_path), n_val=1, n_cond=1, mesh_xy=mesh, n_occ=1,
        cell_volume=20.0, inject_head=False, sym=sentinel_sym,
    )
    assert len(open_calls) == 1, f"Expected 1 consolidated metadata HDF5 open, got {len(open_calls)}"
    assert seen_payload_kwargs["sym"] is sentinel_sym
    assert seen_payload_kwargs["header"]["gw_compute_mode"] == "cohsex"

    # Verify MPA refusal still fires directly from consolidated header with 1 open
    mpa_path = tmp_path / "mpa.h5"
    _write_min_v3(mpa_path, mode="mpa")
    open_calls.clear()
    with pytest.raises(ValueError, match="GATE bse_mpa_w0"):
        bse_loading.load_bse_data_from_restart_sharded(
            str(mpa_path), n_val=1, n_cond=1, mesh_xy=mesh, n_occ=1, cell_volume=20.0)
    assert len(open_calls) == 1


def test_p6_commit_state_encode_decode_0d_ndarray_and_read_metadata_roundtrip(tmp_path):
    """Verify commit_state._encode_payload/_decode_payload preserve 0-D ndarrays across P>1 broadcast."""
    import json
    from file_io import commit_state as cs
    from file_io import restart_bundle as rb

    def _roundtrip(obj):
        encoded = cs._encode_payload(obj)
        wire = json.loads(json.dumps(encoded))
        return cs._decode_payload(wire)

    # 1. Exact 0-D ndarray round-trip across dtypes (incl. complex(vhead) and object)
    samples = [
        np.asarray(1.25, dtype=np.float64),
        np.asarray(1.25 + 0.5j, dtype=np.complex128),
        np.asarray(1.25 + 0.0j, dtype=np.complex128),
        np.asarray(-7, dtype=np.int32),
        np.asarray(True, dtype=np.bool_),
        np.array("scalar_obj", dtype=object),
    ]
    for arr in samples:
        assert arr.shape == ()
        dec = _roundtrip(arr)
        assert isinstance(dec, np.ndarray)
        assert dec.shape == (), f"0-D shape corrupted to {dec.shape} for dtype {arr.dtype}"
        assert dec.dtype == arr.dtype
        assert dec.item() == arr.item()

    vhead_dec = _roundtrip(np.asarray(1.25 + 0.0j, dtype=np.complex128))
    assert complex(vhead_dec) == 1.25 + 0.0j

    # Strided non-contiguous >0-D array still round-trips cleanly
    strided = np.arange(12, dtype=np.float64).reshape(3, 4)[:, ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    strided_dec = _roundtrip(strided)
    assert strided_dec.shape == (3, 2)
    np.testing.assert_array_equal(strided_dec, strided)

    # 2. Full read_metadata() + JSON encode/decode round-trip (as rank0_read_payload executes on P>1)
    h5_path = tmp_path / "restart_vhead.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("restart_format_version", data=np.int64(3))
        f.attrs["gw_compute_mode"] = "cohsex"
        f.attrs["centroids_charge_md5"] = "deadbeef"
        f.create_dataset("enk_full", data=np.array([[-0.5, 0.5]], dtype=np.float64))
        f.create_dataset("kgrid", data=np.array([1, 1, 1], dtype=np.int64))
        f.create_dataset("psi_parent_k_rows", data=np.array([0], dtype=np.int64))
        f.create_dataset("band_window", data=np.array([0, 0, 1, 2, 2], dtype=np.int64))
        f.create_dataset("band_window_carrier", data=np.array([0, 0, 1, 2, 2], dtype=np.int64))
        f.create_dataset("band_window_split", data=np.array([2, 2], dtype=np.int64))
        f.create_dataset("band_window_schema", data=np.int64(rb.BAND_WINDOW_SCHEMA_VERSION))
        f.create_dataset("n_rmu_logical", data=np.int64(2))
        f.create_dataset("psi_parent_y", data=np.ones((1, 2, 1, 2), dtype=np.complex128))
        f.create_dataset("vhead", data=np.complex128(31.25 + 0.0j))
        f.create_dataset("whead", data=np.array([18.0 + 0.0j], dtype=np.complex128))
        f.create_dataset("G0_mu_nu", data=np.array([1.0, 0.5], dtype=np.complex128))
        w0 = f.create_dataset("W0_qmunu", data=np.ones((1, 2, 2), dtype=np.complex128))
        w0.attrs["W0_ready"] = True

    meta = rb.read_metadata(str(h5_path))
    meta_dec = _roundtrip(meta)
    assert meta_dec["bare_head"].shape == ()
    assert complex(meta_dec["bare_head"]) == 31.25 + 0.0j
    assert meta_dec["family_dtypes"]["charge"] == np.dtype(np.complex128)
    np.testing.assert_array_equal(meta_dec["energies"], meta["energies"])
    np.testing.assert_array_equal(meta_dec["screened_head"], meta["screened_head"])
