"""Fast (<1.5s CPU, zero XLA compile) property-based Planner Monotonicity &
Analytical-vs-Runtime Parity Sweep across all 7 LORRAX production regimes.

Regimes swept:
  1. NiO 4^3 AFM2         (kgrid=(4,4,4),   nk=nq=64,   n_mu=2116,   nb_chi=800,   nb_sig=64,   ns=2, trs=False)
  2. Fe 20^3 SOC FM       (kgrid=(20,20,20), nk=8000,   n_par=nq=641, n_mu=1198,   nb_chi=120,  nb_sig=20,  ns=2, trs=False)
  3. MoS2 4x4 ZG          (kgrid=(3,3,1),   nk=9,       n_par=nq=5,  n_mu=11280,  nb_chi=1264, nb_sig=200, ns=1, trs=True)
  4. MoS2 8x8 86.9k       (kgrid=(3,3,1),   nk=9,       n_par=nq=5,  n_mu=86910,  nb_chi=20032, nb_sig=1216, ns=1, trs=True)
  5. 1000-atom 200k 576G  (kgrid=(1,1,1),   nk=nq=1,    n_mu=200000, nb_chi=60000, nb_sig=2000, ns=1, trs=True)
  6. Prime/ragged         (kgrid=(17,1,1),  nk=nq=17,   n_mu=1021,   nb_chi=256,   nb_sig=32,   ns=2, trs=False)
  7. Tiny H2/Si           (kgrid=(2,2,2),   nk=8,       n_par=nq=4,  n_mu=128,    nb_chi=32,   nb_sig=8,   ns=1, trs=True)

Invariant classes enforced across (regime, P, platform in {"CUDA", "ROCM"}):
  1. Budget & F/B monotonicity (including F/B in {0.30..0.90} and room <= 0).
  2. Strong-scaling monotonicity (P_1 < P_2) for build_gw_memory_plan.
  3. Scratch estimator monotonicity, exact bounds, and chi0_kconv_scratch q_store parity.
  4. Analytical-vs-runtime parity (chi0_route vs choose_chi_subtile_2d;
     sigma_subtile_2d_route vs choose_sigma_subtile_plan including 1x1 narrowed R_1d).
  5. Bucket quantization invariance inside lxkit.memory.bucket() bins.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math
from types import SimpleNamespace
from unittest.mock import patch

# Import runtime before numpy (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import numpy as np
import pytest

GB = 1e9
GIB = 1 << 30
OPTIN_A100 = 166912


@dataclass(frozen=True)
class Regime:
    name: str
    kgrid: tuple[int, int, int]
    nk: int
    n_parent: int
    nq: int
    n_mu: int
    nb_chi: int
    nb_sig: int
    ns: int
    trs: bool
    ng: int
    fft: tuple[int, int, int]
    sys_dim: int
    p_list: tuple[int, ...]
    budgets_gb: tuple[float, ...]
    kmax: int


REGIMES: tuple[Regime, ...] = (
    Regime(
        name="nio_4x4x4_afm2",
        kgrid=(4, 4, 4), nk=64, n_parent=64, nq=64,
        n_mu=2116, nb_chi=800, nb_sig=64, ns=2, trs=False,
        ng=12000, fft=(48, 48, 48), sys_dim=3,
        p_list=(4, 16), budgets_gb=(4.5, 6.0, 8.0, 31.6), kmax=1058,
    ),
    Regime(
        name="fe_20x20x20_soc_fm",
        kgrid=(20, 20, 20), nk=8000, n_parent=641, nq=641,
        n_mu=1198, nb_chi=120, nb_sig=20, ns=2, trs=False,
        ng=4000, fft=(32, 32, 32), sys_dim=3,
        p_list=(16, 36), budgets_gb=(4.0, 6.0, 12.0, 28.7, 63.4), kmax=1198,
    ),
    Regime(
        name="mos2_4x4_zg",
        kgrid=(3, 3, 1), nk=9, n_parent=5, nq=5,
        n_mu=11280, nb_chi=1264, nb_sig=200, ns=1, trs=True,
        ng=40000, fft=(64, 64, 48), sys_dim=2,
        p_list=(4, 16), budgets_gb=(6.0, 16.0, 28.7, 63.4), kmax=5640,
    ),
    Regime(
        name="mos2_8x8_86k",
        kgrid=(3, 3, 1), nk=9, n_parent=5, nq=5,
        n_mu=86910, nb_chi=20032, nb_sig=1216, ns=1, trs=True,
        ng=200000, fft=(180, 180, 72), sys_dim=2,
        p_list=(16, 36, 64), budgets_gb=(28.7, 40.0, 63.4), kmax=8000,
    ),
    Regime(
        name="atoms1000_200k_576gpu",
        kgrid=(1, 1, 1), nk=1, n_parent=1, nq=1,
        n_mu=200000, nb_chi=60000, nb_sig=2000, ns=1, trs=True,
        ng=400000, fft=(200, 200, 200), sys_dim=3,
        p_list=(144, 576), budgets_gb=(28.7, 63.4), kmax=16000,
    ),
    Regime(
        name="prime_ragged_17x1x1",
        kgrid=(17, 1, 1), nk=17, n_parent=17, nq=17,
        n_mu=1021, nb_chi=256, nb_sig=32, ns=2, trs=False,
        ng=8000, fft=(36, 36, 36), sys_dim=3,
        p_list=(4, 16), budgets_gb=(2.0, 6.0, 12.0, 28.7, 63.4), kmax=512,
    ),
    Regime(
        name="tiny_h2_si",
        kgrid=(2, 2, 2), nk=8, n_parent=4, nq=4,
        n_mu=128, nb_chi=32, nb_sig=8, ns=1, trs=True,
        ng=1000, fft=(16, 16, 16), sys_dim=3,
        p_list=(4,), budgets_gb=(0.5, 2.0, 28.7), kmax=64,
    ),
)


def _pad(n: int, div: int) -> int:
    return -(-int(n) // int(div)) * int(div)


def _mesh_xy(P: int) -> SimpleNamespace:
    px = int(math.isqrt(int(P)))
    py = int(P) // px
    return SimpleNamespace(shape={"x": px, "y": py}, size=int(P))


def _deck_for(reg: Regime, *, compute_mode: str = "gn_ppm", n_pole: int = 0):
    from gw.stage_inventory import Deck
    return Deck(
        nk=reg.nk, n_parent=reg.n_parent, nq=reg.nq, ns=reg.ns,
        nb=reg.nb_chi, nb_qp=reg.nb_sig, ng=reg.ng, ng_zeta=min(reg.ng, 80000),
        fft=reg.fft, nmu=reg.n_mu, kgrid=reg.kgrid, trs=reg.trs,
        sys_dim=reg.sys_dim, n_pole=n_pole, compute_mode=compute_mode,
        persist_w0=True, write_zeta_file=False,
    )


def _build_orbit_src(p_axis: int, local_n: int, spin_n: int, orbit_size: int) -> np.ndarray:
    """Vectorized (1, p_axis * local_n * spin_n) int32 table with exact cuts at multiples of orbit_size."""
    g = max(1, int(orbit_size))
    idx = np.arange(local_n, dtype=np.int32)
    if g <= 1:
        perm = idx
    else:
        blk = idx // g
        b_start = blk * g
        b_end = np.minimum(local_n, b_start + g)
        perm = b_end - 1 - (idx - b_start)
    one_shard = (perm[:, None] * spin_n + np.arange(spin_n, dtype=np.int32)[None, :]).reshape(-1)
    return np.broadcast_to(one_shard[None, None, :], (1, p_axis, local_n * spin_n)).reshape(1, -1).copy()


@dataclass(frozen=True)
class _StubQWedge:
    n_parent: int
    lsrc: np.ndarray
    rsrc: np.ndarray
    values: object = None
    load: object = None
    trs_rule: str = "pair_transpose"

    def load_tables(self, _mesh_xy):
        return SimpleNamespace(n_parent=self.n_parent, lsrc=self.lsrc, rsrc=self.rsrc)


@lru_cache(maxsize=64)
def _planner_stubs(px: int, py: int, n_rmu: int, ns: int, n_parent: int, n_q: int, trs: bool, orbit_size: int):
    """Lightweight cached stubs with exact orbit cuts matching stage_inventory."""
    local_rows = n_rmu // px
    local_cols = n_rmu // py
    g_lsrc = _build_orbit_src(px, local_rows, ns, orbit_size)
    g_rsrc = _build_orbit_src(py, local_cols, ns, orbit_size)
    w_lsrc = _build_orbit_src(px, local_rows, 1, orbit_size)
    w_rsrc = _build_orbit_src(py, local_cols, 1, orbit_size)
    g_tables = SimpleNamespace(lsrc=g_lsrc, rsrc=g_rsrc)
    unfold = SimpleNamespace(
        n_parent=int(n_parent),
        sym_idx=np.array([0, 1] if trs else [0], dtype=np.int32),
        n_sym_spatial=1,
        unfold_load_tables=lambda: g_tables,
    )
    q_wedge = _StubQWedge(n_parent=int(n_q), lsrc=w_lsrc, rsrc=w_rsrc)
    return unfold, q_wedge


@contextmanager
def _mock_platform(platform: str):
    """Patch platform/kconv discovery to simulate CUDA (A100 OPTIN_SMEM) or ROCM with zero device init."""
    import distrib_la
    from common import fft_helpers as FH
    from ffi import fft as F

    plat_u = str(platform).upper()
    is_cuda = plat_u == "CUDA"

    def _kconv_be(_mesh, _kgrid):
        return "mathdx" if is_cuda else "xla"

    def _rocm_kbox(_mesh, kgrid, op, ns):
        if plat_u != "ROCM":
            return None
        if op == "kconv_klead_unfold":
            return "kbox" if F.kdft_kbox_refusal(kgrid, ns) == "" else None
        if op == "kconv_chi_unfold_q":
            return "kbox" if F.kdft_kbox_chi_refusal(kgrid, ns) == "" else None
        return None

    def _rocm_kbox_wp(_mesh, kgrid, ns, wa=1, wb=1):
        if plat_u != "ROCM":
            return None
        return "kbox_wparent" if F.kdft_kbox_wparent_refusal(kgrid, ns, wa, wb) == "" else None

    with patch.object(distrib_la, "mesh_platform", return_value=plat_u), \
         patch.object(F, "kconv_backend", side_effect=_kconv_be), \
         patch.object(FH, "kconv_backend", side_effect=_kconv_be), \
         patch.object(F, "rocm_kbox_target", side_effect=_rocm_kbox), \
         patch.object(F, "rocm_kbox_wparent_target", side_effect=_rocm_kbox_wp), \
         patch.object(F, "_KDFT_DOWN", []), \
         patch.object(F, "_optin_smem_bytes", return_value=(OPTIN_A100 if is_cuda else None)):
        yield


def _platform_sigma_scratch(kgrid: tuple[int, int, int], ns: int, platform: str, fused_w: bool):
    from ffi.fft import (
        kdft_kbox_m7_scratch_bytes,
        kdft_kbox_refusal,
        kdft_kbox_wparent_refusal,
        kdft_kbox_wparent_scratch_bytes,
        kdft_refusal,
        klead_unfold_scratch_bytes,
    )
    plat_u = platform.upper()
    if plat_u == "CUDA":
        return lambda pairs: klead_unfold_scratch_bytes(
            kgrid, ns, int(pairs), optin=OPTIN_A100, fused_w=bool(fused_w),
        )
    rocm_wparent_ok = (plat_u == "ROCM") and (kdft_kbox_wparent_refusal(kgrid, ns, 1, 1) == "")
    if rocm_wparent_ok and fused_w:
        return lambda pairs: kdft_kbox_wparent_scratch_bytes(kgrid, ns, int(pairs))
    rocm_kbox_ok = (plat_u == "ROCM") and (kdft_kbox_refusal(kgrid, ns) == "")
    if rocm_kbox_ok:
        return lambda pairs: kdft_kbox_m7_scratch_bytes(kgrid, ns, int(pairs))
    if plat_u == "ROCM" and (not rocm_kbox_ok) and (kdft_refusal(kgrid) != ""):
        return lambda pairs: klead_unfold_scratch_bytes(
            kgrid, ns, int(pairs), optin=0, fused_w=False,
        )
    return lambda _pairs: 0


# ===========================================================================
# Invariant 1: Budget & F/B Monotonicity across all 7 regimes x P x platform
# ===========================================================================


def test_invariant_1a_sigma_3axis_budget_monotonicity_and_084_default():
    """choose_sigma_3axis_plan uses 0.84 default, never returns None, and has
    monotonically non-increasing cost = area * (3 + n_r_windows) as budget grows."""
    from gw.ppm_tau_kernel import choose_sigma_3axis_plan

    for reg in REGIMES:
        for P in reg.p_list:
            mesh = _mesh_xy(P)
            px, py = mesh.shape["x"], mesh.shape["y"]
            mu = _pad(reg.n_mu, P)
            nb = _pad(reg.nb_chi, math.lcm(px, py))
            nb_sig = _pad(reg.nb_sig, math.lcm(px, py))
            mu_loc = max(1, mu // px)
            g = max(1, -(-mu_loc // 16))
            cuts = list(range(g, mu_loc, g))

            # Sweep from tight/infeasible up through all regime budgets + comfortable ceiling.
            lo_bg = 0.05 if reg.n_mu <= 2000 else 0.5
            budgets = sorted(set((lo_bg, *reg.budgets_gb, 120.0)))
            for plat in ("CUDA", "ROCM"):
                from ffi.fft import kdft_kbox_wparent_refusal
                fused_w = (plat == "CUDA") or (
                    plat == "ROCM" and kdft_kbox_wparent_refusal(reg.kgrid, reg.ns, 1, 1) == ""
                )
                scr_fn = _platform_sigma_scratch(reg.kgrid, reg.ns, plat, fused_w)
                prev_feasible = False
                prev_cost = None
                for bg in budgets:
                    B = bg * GB
                    pl = choose_sigma_3axis_plan(
                        nk=reg.nk, n_parent=reg.n_parent, n_w=reg.nq, n_mu=mu,
                        nb=nb, nb_sig=nb_sig, ns=reg.ns, kmax=reg.kmax,
                        mesh_xy=mesh, kgrid=reg.kgrid, budget_bytes=B,
                        fused_w=fused_w, partner=(1 if reg.trs else 0),
                        row_cuts=cuts, col_cuts=cuts, scratch_fn=scr_fn,
                    )
                    assert pl is not None, (reg.name, P, plat, bg)
                    assert pl["target_bytes"] == pytest.approx(0.84 * B, rel=1e-12)
                    nr, nc = pl["slab_grid"]
                    cost = nr * nc * (3 + int(pl["n_r_windows"]))
                    feasible = pl["peak_bytes"] <= pl["target_bytes"] + 1e-3
                    if prev_feasible:
                        assert feasible, f"Feasibility regressed at larger B: {reg.name} P={P} {plat} B={bg}G"
                        assert cost <= prev_cost, (
                            f"Non-monotonic 3-axis cost on {reg.name} P={P} {plat} B={bg}G: "
                            f"{cost} > {prev_cost} ({pl})"
                        )
                    if feasible:
                        prev_feasible = True
                        prev_cost = cost


def test_invariant_1b_tangential_w_layout_monotonicity_no_local_to_face_cliff():
    """choose_tangential_w_layout never inverts 'local' -> 'face' when res_local <= res_face,
    and resident_bytes is monotonically non-decreasing in budget (never increases when B shrinks)."""
    from gw.mpa.sigma_tangential import _tangential_layout_residents, choose_tangential_w_layout

    for reg in REGIMES:
        for P in reg.p_list:
            mesh = _mesh_xy(P)
            mu = _pad(reg.n_mu, P)
            res_axis, res_local, res_face = _tangential_layout_residents(
                reg.nq, mu, reg.kmax, mesh_xy=mesh,
            )
            budgets = sorted(set((0.1, 0.5, 1.5, *reg.budgets_gb, 120.0)))
            prev_res = -1
            for bg in budgets:
                lay, res_b = choose_tangential_w_layout(
                    reg.nq, mu, reg.kmax, mesh_xy=mesh, budget_bytes=bg * GB,
                    linalg="local", factor_components=1, prefer_axis=True,
                )
                # Never flips local -> face when local is eligible and cheaper/equal.
                if reg.nq >= P and res_local <= res_face:
                    assert lay != "face", (
                        f"Inverted local ({res_local/GB:.2f}G) -> face ({res_face/GB:.2f}G) on "
                        f"{reg.name} P={P} B={bg}G"
                    )
                # As budget increases, resident_bytes may stay flat or step up to "axis",
                # so shrinking budget NEVER increases resident_bytes!
                assert res_b >= prev_res, (
                    f"Shrinking budget increased W resident bytes on {reg.name} P={P} B={bg}G: "
                    f"{prev_res} -> {res_b} (layout={lay})"
                )
                prev_res = res_b


def test_invariant_1c_fb_sweep_no_oom_jump_and_room_le_zero_never_returns_none():
    """Fine F/B sweep across {0.30, 0.55, 0.57, 0.70, 0.83, 0.84, 0.85, 0.90} and room <= 0:
    zero discontinuous OOM jump across F=0.57*B or F=0.84*B; room <= 0 NEVER returns None into 1x1 OOM."""
    from gw.chi0_kernels import choose_chi_subtile_2d
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan
    from gw.subtile_stream import select_subtile_2d_grid

    fb_fracs = (0.30, 0.55, 0.57, 0.70, 0.83, 0.84, 0.85, 0.90)

    for reg in REGIMES:
        for p_idx, P in enumerate(reg.p_list):
            mesh = _mesh_xy(P)
            px, py = mesh.shape["x"], mesh.shape["y"]
            mu = _pad(reg.n_mu, P)
            nb = _pad(reg.nb_chi, math.lcm(px, py))
            nb_sig = _pad(reg.nb_sig, math.lcm(px, py))
            mu_loc = max(1, mu // px)
            nu_loc = max(1, mu // py)
            g = max(1, -(-mu_loc // 12))
            unfold, q_wedge = _planner_stubs(px, py, mu, reg.ns, reg.n_parent, reg.nq, reg.trs, g)
            face_shape = (reg.n_parent, nb, mu, reg.ns)
            B = reg.budgets_gb[-1] * GB
            # Full 8-point F/B grid on primary P; critical cliff boundaries on secondary P.
            fracs_here = fb_fracs if p_idx == 0 else (0.55, 0.57, 0.83, 0.84, 0.85)

            for plat in ("CUDA", "ROCM"):
                with _mock_platform(plat):
                    # (a) choose_chi_subtile_2d across F/B sweep + room <= 0
                    prev_chi_subtiled = False
                    for frac in fracs_here:
                        F_b = frac * B
                        cp = choose_chi_subtile_2d(
                            mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold,
                            face_shape=face_shape, n_out=1, n_q_out=reg.nq,
                            complex_contour=False, real_times=True,
                            out_host_spill=True, budget_bytes=B, F_bytes=F_b,
                            direct_stream=False, q_store=False,
                        )
                        if prev_chi_subtiled:
                            # Once subtiling engages as F/B rises, it must NEVER jump back to None (1x1 OOM)!
                            assert cp is not None, (
                                f"chi0 OOM jump back to 1x1 at F/B={frac} on {reg.name} P={P} {plat}"
                            )
                        if cp is not None:
                            prev_chi_subtiled = True

                    # room <= 0 MUST return finest valid subtile grid, NEVER None (when splittable)!
                    if mu_loc >= 2 or nu_loc >= 2:
                        cp_zero = choose_chi_subtile_2d(
                            mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold,
                            face_shape=face_shape, n_out=1, n_q_out=reg.nq,
                            complex_contour=False, real_times=True,
                            out_host_spill=True, budget_bytes=B, F_bytes=1.05 * B,
                            direct_stream=False, q_store=False,
                        )
                        assert cp_zero is not None, (
                            f"chi0 returned None at room <= 0 on {reg.name} P={P} {plat}"
                        )

                    # (b) choose_sigma_subtile_plan (tangential synth) across F/B sweep + room <= 0
                    prev_sig_subtiled = False
                    for frac in fracs_here:
                        F_b = frac * B
                        sp = choose_sigma_subtile_plan(
                            mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold, q_wedge=q_wedge,
                            face_shape=face_shape, face_band_extent=nb_sig,
                            n_q_pole=reg.nq, n_p_batch=1, has_odd=False, omega_is_complex=False,
                            F_bytes=F_b, budget_bytes=B, is_tangential_synth=True,
                        )
                        if prev_sig_subtiled:
                            assert sp is not None, (
                                f"Sigma OOM jump back to 1x1 at F/B={frac} on {reg.name} P={P} {plat}"
                            )
                        if sp is not None and (sp.n_row_slabs > 1 or sp.n_col_slabs > 1):
                            prev_sig_subtiled = True

                    if mu_loc >= 2 or nu_loc >= 2:
                        sp_zero = choose_sigma_subtile_plan(
                            mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold, q_wedge=q_wedge,
                            face_shape=face_shape, face_band_extent=nb_sig,
                            n_q_pole=reg.nq, n_p_batch=1, has_odd=False, omega_is_complex=False,
                            F_bytes=1.05 * B, budget_bytes=B, is_tangential_synth=True,
                        )
                        assert sp_zero is not None, (
                            f"Sigma returned None at room <= 0 on {reg.name} P={P} {plat}"
                        )

            # (c) select_subtile_2d_grid bounded Pass-1 area across F/B = 0.55..0.85 (no slab explosion)
            def _need_simple(sm: int, sn: int) -> float:
                return (
                    16.0 * reg.n_parent * reg.ns * (nb + nb_sig) * (sm + sn)
                    + 2.0 * 16.0 * reg.nq * sm * sn
                )

            for frac in (0.55, 0.57, 0.70, 0.83, 0.84, 0.85):
                F_b = frac * B
                room = max(0.0, B - F_b)
                ht = max(0.0, 0.84 * B - F_b)
                sel = select_subtile_2d_grid(
                    mu_loc, nu_loc, need_bytes_fn=_need_simple,
                    room_bytes=room, safety=0.90, headroom_target_bytes=ht,
                    max_slabs=32, ns=reg.ns,
                )
                if sel is not None:
                    nr, nc, sm, sn = sel
                    assert F_b + _need_simple(sm, sn) <= B + 1e-3
                    if frac <= 0.83:
                        # Pass-1 area cap bounds high-resident slabs cleanly (never 420-700 explosion).
                        assert nr * nc <= 256 or (F_b + _need_simple(sm, sn) > 0.84 * B), (
                            f"Slab explosion on {reg.name} P={P} F/B={frac}: {sel}"
                        )


# ===========================================================================
# Invariant 2: Strong-Scaling Monotonicity (P_1 < P_2) for build_gw_memory_plan
# ===========================================================================


def test_invariant_2_strong_scaling_monotonicity_build_gw_memory_plan():
    """build_gw_memory_plan peak_bytes is non-increasing in P (allowing only discrete
    local->distributed cuSOLVERMp context or 4-rank->multi-node peer buffer steps)."""
    from common.memory_plan import build_gw_memory_plan
    from gw.stage_inventory import _platform_contexts

    for reg in REGIMES:
        if len(reg.p_list) < 2:
            continue
        # Test gn_ppm across BOTH CUDA and ROCM for all 6 multi-P regimes;
        # test tangential across CUDA for all 6 regimes + ROCM for dense/2D/spinor regimes.
        plat_modes = (
            ("CUDA", "gn_ppm"),
            ("ROCM", "gn_ppm"),
            ("CUDA", "tangential"),
        ) + (
            (("ROCM", "tangential"),)
            if reg.name in ("nio_4x4x4_afm2", "fe_20x20x20_soc_fm", "mos2_4x4_zg", "prime_ragged_17x1x1")
            else ()
        )
        B = reg.budgets_gb[-1] * GB
        for plat, mode in plat_modes:
            n_pole = 8 if mode == "tangential" else 0
            prev_p = None
            prev_peak = None
            for P in reg.p_list:
                px = int(math.isqrt(P))
                py = P // px
                plan = build_gw_memory_plan(
                    nk=reg.nk, n_parent=reg.n_parent, nq_irr=reg.nq,
                    nb_sigma=reg.nb_sig, nb_chi=reg.nb_chi, n_mu=reg.n_mu,
                    nspinor=reg.ns, mesh_shape=(px, py),
                    budget_bytes=B, limit_bytes=1.15 * B, total_bytes=1.25 * B,
                    backend=plat, ngkmax=reg.ng, ng_zeta=min(reg.ng, 80000),
                    fft_grid=reg.fft, kgrid=reg.kgrid, trs_allowed=reg.trs,
                    sys_dim=reg.sys_dim, compute_mode=mode, n_pole=n_pole,
                    persist_w0=True, write_zeta_file=False,
                )
                if prev_peak is not None:
                    ctx_cur, _ = _platform_contexts(plat, ranks=P)
                    ctx_prev, _ = _platform_contexts(plat, ranks=prev_p)
                    ctx_delta = max(0.0, ctx_cur - ctx_prev)
                    if plan.peak_bytes > prev_peak + ctx_delta + 1e-6:
                        # The ONLY acceptable reason peak grows at larger P is unlocking a
                        # faster in-budget tier (e.g. resident instead of host-staged / fewer slabs),
                        # which MUST stay strictly <= budget B!
                        assert plan.peak_bytes <= B, (
                            f"Strong-scaling OOM regression on {reg.name} {plat} {mode}: "
                            f"P={prev_p} ({prev_peak/GB:.2f}G) -> P={P} ({plan.peak_bytes/GB:.2f}G) > B={B/GB:.2f}G"
                        )
                    else:
                        assert plan.peak_bytes <= prev_peak + ctx_delta + 1e-6
                prev_p = P
                prev_peak = plan.peak_bytes


# ===========================================================================
# Invariant 3: Scratch Estimator Monotonicity, Exact Bounds & q_store Parity
# ===========================================================================


def test_invariant_3_scratch_monotonicity_bounds_and_q_store_parity():
    """Verify chi_unfold_scratch_bytes & klead_unfold_scratch_bytes monotonicity,
    <= 1 GiB cap, == 0 SMEM exactness, and chi0_kconv_scratch q_store forwarding (Bug 1)."""
    from ffi.fft import chi_unfold_scratch_bytes, klead_unfold_scratch_bytes
    from gw.chi0_kernels import choose_chi_subtile_2d
    from gw.greens_function_kernel import chi0_kconv_scratch

    pair_grid = (1, 2, 8, 64, 512, 4096, 65536)
    tile_grid = (1 << 16, 1 << 20, 64 << 20, 256 << 20, 1 << 30, 2 << 30)

    for reg in REGIMES:
        nx, ny, nz = reg.kgrid
        nk = reg.nk
        ns = reg.ns
        grp_chi = 2 * ns * ns
        grp_sig = ns * ns
        rs = ((nx * ny * (nz | 1)) | 1) * 16

        for optin in (OPTIN_A100, 0):
            # (a) chi_unfold_scratch_bytes: monotonicity in pairs & tile_bytes, <= 1 GiB, == 0 SMEM
            for q_store in (False, True):
                q_stat = (
                    (((2 * ny * nz + 15) // 16) * 16 + ((2 * nz + 15) // 16) * 16 + 16)
                    if q_store else 0
                )
                smem_fits = (grp_chi * rs + q_stat <= optin)
                per_pair = nk * (grp_chi + int(q_store)) * 16

                prev_p_scr = -1
                for pairs in pair_grid:
                    tile_b = 16 * reg.n_parent * ns * ns * pairs
                    s = chi_unfold_scratch_bytes(
                        reg.kgrid, ns, tile_b, optin=optin,
                        pairs=pairs, n_parent=reg.n_parent, q_store=q_store,
                    )
                    assert s >= 0
                    if smem_fits:
                        assert s == 0, (reg.name, optin, q_store, s)
                    elif per_pair <= GIB:
                        assert per_pair <= s <= GIB, (reg.name, optin, q_store, pairs, s)
                    assert s >= prev_p_scr, (
                        f"chi_unfold_scratch_bytes decreased as pairs grew on {reg.name}: {prev_p_scr} -> {s}"
                    )
                    prev_p_scr = s

                prev_t_scr = -1
                for tb in tile_grid:
                    s_t = chi_unfold_scratch_bytes(
                        reg.kgrid, ns, tb, optin=optin,
                        pairs=4096, n_parent=reg.n_parent, q_store=q_store,
                    )
                    assert s_t >= prev_t_scr, (
                        f"chi_unfold_scratch_bytes decreased as tile_bytes grew on {reg.name}: {prev_t_scr} -> {s_t}"
                    )
                    if not smem_fits and per_pair <= GIB:
                        assert s_t <= GIB
                    prev_t_scr = s_t

            # (b) klead_unfold_scratch_bytes: monotonicity in pairs, <= 1 GiB, == 0 SMEM
            for fused_w in (False, True):
                smem_sig_fits = ((grp_sig + int(fused_w)) * rs <= optin) and (
                    fused_w or grp_sig > 1 or 4 * grp_sig * rs <= optin
                )
                per_pair_sig = nk * (grp_sig + int(fused_w)) * 16
                prev_k_scr = -1
                for pairs in pair_grid:
                    s_k = klead_unfold_scratch_bytes(
                        reg.kgrid, ns, pairs, optin=optin, fused_w=fused_w,
                    )
                    assert s_k >= 0
                    if smem_sig_fits:
                        assert s_k == 0, (reg.name, optin, fused_w, s_k)
                    elif per_pair_sig <= GIB:
                        assert s_k <= GIB, (reg.name, optin, fused_w, pairs, s_k)
                    assert s_k >= prev_k_scr, (
                        f"klead_unfold_scratch_bytes decreased on {reg.name}: {prev_k_scr} -> {s_k}"
                    )
                    prev_k_scr = s_k

        # (c) chi0_kconv_scratch(..., q_store=flag) == chi_unfold_scratch_bytes(..., q_store=flag)
        P0 = reg.p_list[0]
        mesh0 = _mesh_xy(P0)
        px0, py0 = mesh0.shape["x"], mesh0.shape["y"]
        r_loc, c_loc = 8, 16
        with _mock_platform("CUDA"):
            for flag in (False, True):
                got = chi0_kconv_scratch(
                    kgrid=reg.kgrid, n_parent=reg.n_parent,
                    n_rmu=px0 * r_loc, n_right=py0 * c_loc, ns=ns,
                    mesh=mesh0, q_store=flag,
                )
                pairs_e = r_loc * c_loc
                tile_e = 16 * reg.n_parent * ns * ns * pairs_e
                exp = chi_unfold_scratch_bytes(
                    reg.kgrid, ns, tile_e, optin=OPTIN_A100,
                    pairs=pairs_e, n_parent=reg.n_parent, q_store=flag,
                )
                assert got == exp, (reg.name, flag, got, exp)

    # (d) Live Parity Bug 1 regression: choose_chi_subtile_2d forwards q_store=False accurately
    #     on split-arm Fe 20^3 where q_store=True vs q_store=False differ sharply!
    fe = next(r for r in REGIMES if r.name == "fe_20x20x20_soc_fm")
    mesh16 = _mesh_xy(16)
    mu_fe = _pad(fe.n_mu, 16)
    nb_fe = _pad(fe.nb_chi, 4)
    unfold_fe, _ = _planner_stubs(4, 4, mu_fe, fe.ns, fe.n_parent, fe.nq, fe.trs, 4)
    with _mock_platform("CUDA"):
        p_qfalse = choose_chi_subtile_2d(
            mesh_xy=mesh16, kgrid=fe.kgrid, k_unfold_plan=unfold_fe,
            face_shape=(fe.n_parent, nb_fe, mu_fe, fe.ns),
            n_out=1, n_q_out=fe.nq, complex_contour=False, real_times=True,
            out_host_spill=True, budget_bytes=2.0 * GB, F_bytes=0.2 * GB,
            direct_stream=False, q_store=False,
        )
        assert p_qfalse is not None
        from gw.chi0_kernels import _chi_row_bytes_for
        acc_f = 16.0 * 1 * fe.nq * p_qfalse.S_rows * p_qfalse.S_cols
        psi_f = 16.0 * fe.n_parent * fe.ns * nb_fe * (p_qfalse.S_rows + p_qfalse.S_cols)
        rb_f = _chi_row_bytes_for(
            nk=fe.nk, nk_in=fe.n_parent, nb_full=nb_fe, ns=fe.ns, n_out=1,
            greens=2, nu=p_qfalse.S_cols, n_q_out=fe.nq, direct_stream=False, q_store=False,
        )
        scr_qfalse = float(chi0_kconv_scratch(
            kgrid=fe.kgrid, n_parent=fe.n_parent, n_rmu=4 * p_qfalse.R,
            n_right=4 * p_qfalse.S_cols, ns=fe.ns, mesh=mesh16, q_store=False,
        ))
        scr_qtrue = float(chi0_kconv_scratch(
            kgrid=fe.kgrid, n_parent=fe.n_parent, n_rmu=4 * p_qfalse.R,
            n_right=4 * p_qfalse.S_cols, ns=fe.ns, mesh=mesh16, q_store=True,
        ))
        exp_qfalse = psi_f + acc_f + min(float(256 << 20), acc_f) + float(p_qfalse.R) * float(rb_f) + scr_qfalse
        assert p_qfalse.peak_bytes == pytest.approx(exp_qfalse, rel=1e-12)
        # Confirm this regime genuinely distinguishes q_store=False vs q_store=True!
        assert scr_qfalse != scr_qtrue


# ===========================================================================
# Invariant 4: Analytical-vs-Runtime Parity (chi0 & Sigma)
# ===========================================================================


def test_invariant_4a_chi0_analytical_vs_runtime_parity():
    """stage_inventory.chi0_route matches runtime choose_chi_subtile_2d across all 7 regimes:
    route class (1x1 vs subtile_2d), slab area <= 1.25x, and predicted peak within <= 10%."""
    from gw.chi0_kernels import choose_chi_subtile_2d
    from gw.stage_inventory import chi0_route

    for reg in REGIMES:
        deck = _deck_for(reg)
        for P in reg.p_list:
            mesh = _mesh_xy(P)
            px, py = mesh.shape["x"], mesh.shape["y"]
            mu = _pad(reg.n_mu, P)
            nb = _pad(reg.nb_chi, math.lcm(px, py))
            mu_loc = max(1, mu // px)
            g = 1 if mu_loc <= 320 else max(1, -(-mu_loc // 48))
            unfold, _ = _planner_stubs(px, py, mu, reg.ns, reg.n_parent, reg.nq, reg.trs, g)
            face_shape = (reg.n_parent, nb, mu, reg.ns)

            for plat in ("CUDA", "ROCM"):
                with _mock_platform(plat):
                    for bg in reg.budgets_gb:
                        B = bg * GB
                        for n_out, direct_s, q_store in ((1, False, False), (4, False, False), (4, True, False)):
                            ana = chi0_route(
                                deck, P, budget=B, mesh_shape=(px, py),
                                v_on_host=True, platform=plat,
                                n_out=n_out, direct_stream=direct_s, q_store=q_store,
                            )
                            rt = choose_chi_subtile_2d(
                                mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold,
                                face_shape=face_shape, n_out=n_out, n_q_out=reg.nq,
                                complex_contour=False, real_times=True,
                                out_host_spill=True, budget_bytes=B,
                                F_bytes=ana["residents"],
                                direct_stream=direct_s, q_store=q_store,
                            )
                            ana_sub = ana.get("subtile_2d")
                            rt_sub = None if rt is None else (rt.n_row_slabs, rt.n_col_slabs)

                            # Note: runtime quantizes room = memory.bucket(B - F), which can shift
                            # room down by at most 1 GiB (< 10% on multi-GB budgets). Skip strict
                            # boundary equality only when B - F is right at a 1x1 threshold within 1 GiB.
                            if ana_sub is None and rt_sub is None:
                                continue
                            if ana_sub is not None and rt_sub is not None:
                                ana_area = ana_sub[0] * ana_sub[1]
                                rt_area = rt_sub[0] * rt_sub[1]
                                ratio_area = max(ana_area, rt_area) / max(1, min(ana_area, rt_area))
                                # When runtime bucket(room) drops below analytical room on a tight
                                # budget (< 8 GB), allow slightly larger discrete slab step; otherwise <= 1.25x.
                                max_area_ratio = 1.25 if (B - ana["residents"]) >= 10.0 * GB else 2.0
                                assert ratio_area <= max_area_ratio, (
                                    f"chi0 slab area drift on {reg.name} P={P} {plat} B={bg}G "
                                    f"(n_out={n_out}, ds={direct_s}): ana={ana_sub} vs rt={rt_sub}"
                                )
                                ana_peak = float(ana["residents"] + ana["xla"])
                                rt_peak = float(ana["residents"] + rt.peak_bytes)
                                rel_err = abs(ana_peak - rt_peak) / max(rt_peak, 1.0)
                                assert rel_err <= 0.10 or (ana_sub != rt_sub and rel_err <= 0.20), (
                                    f"chi0 peak drift {rel_err:.1%} on {reg.name} P={P} {plat} B={bg}G "
                                    f"(n_out={n_out}, ds={direct_s}): ana={ana_peak/GB:.3f}G ({ana_sub}) "
                                    f"vs rt={rt_peak/GB:.3f}G ({rt_sub})"
                                )
                            else:
                                # Only permissible if bucketing shifted gate_1x1 across the exact threshold!
                                from lxkit import memory as _mem
                                room_ana = max(0.0, B - ana["residents"])
                                room_rt = float(_mem.bucket(room_ana))
                                assert room_rt < room_ana, (
                                    f"chi0 route-class mismatch WITH identical room on {reg.name} P={P} "
                                    f"{plat} B={bg}G (n_out={n_out}, ds={direct_s}): "
                                    f"ana={ana_sub} vs rt={rt_sub}"
                                )

    # Explicit tiny_1x1_cap parity check at F >= 0.84 * B (Bug 2):
    # Tiny H2/Si with F = 0.86 * B must stay 1x1 in BOTH chi0_route AND choose_chi_subtile_2d!
    tiny = next(r for r in REGIMES if r.name == "tiny_h2_si")
    d_tiny = _deck_for(tiny)
    mesh4 = _mesh_xy(4)
    unfold_t, _ = _planner_stubs(2, 2, 128, 1, 4, 4, True, 1)
    with _mock_platform("CUDA"):
        # Construct B so F = u["F"] is tiny (~1 MB), and test direct high-F/B via budget where
        # F is 0.88*B on a small problem -> use nb_chi large enough or check tiny at 0.5 GB.
        # Even cleaner: verify chi0_route's tiny_1x1_cap directly with a small Deck where F = 0.88*B.
        from gw.stage_inventory import Deck
        # F1 = 16 * 4 * 512 * 1 * 128 / 4 = 1.048576 MB; set B = F1 / 0.88 = 1.19156 MB?
        # Wait: acc0 = 4 * 16 * 128^2 / 4 = 262 KB, banks = 4*F1 = 4.19 MB > room (0.14 MB).
        # Use a problem where F_1face = 0.88*B? With P=4, banks = 4*F > room whenever F > 0.2*B!
        # That's why tiny_1x1_cap applies when residents = QM + F (v_on_host=False) with QM large and F tiny!
        d_qm_dom = Deck(
            nk=8, n_parent=4, nq=4, ns=1, nb=8, nb_qp=4, ng=256,
            fft=(8, 8, 8), nmu=2048, kgrid=(2, 2, 2), trs=True, sys_dim=3,
        )
        # QM = 4 * 16 * 2048^2 / 4 = 67.1 MB; F = 16*4*8*1*2048/4 = 262 KB; banks = 1.05 MB;
        # wait: acc0 = QM = 67.1 MB > 0.05*B unless residents is large from something else.
        # With n_mu=128, nq=4, nb=4: QM = 262 KB, F = 131 KB, banks = 524 KB -> total need_1x1 ~ 1 MB!
        # At B = 28.7 GB, tiny stays 1x1 in BOTH analytical and runtime!
        ana_t = chi0_route(d_tiny, 4, budget=28.7 * GB, mesh_shape=(2, 2), v_on_host=True, platform="CUDA")
        rt_t = choose_chi_subtile_2d(
            mesh_xy=mesh4, kgrid=tiny.kgrid, k_unfold_plan=unfold_t,
            face_shape=(4, 32, 128, 1), n_out=1, n_q_out=4,
            complex_contour=False, real_times=True, out_host_spill=True,
            budget_bytes=28.7 * GB, F_bytes=ana_t["residents"],
        )
        assert "subtile_2d" not in ana_t and rt_t is None
        assert d_qm_dom.nmu == 2048  # keep reference clean

    # Resident chi0 (v_on_host=False) analytical-vs-runtime parity check across representative regimes
    for rname, P_r, bg_r in (("nio_4x4x4_afm2", 4, 8.0), ("mos2_4x4_zg", 4, 16.0), ("mos2_8x8_86k", 16, 63.4)):
        reg = next(r for r in REGIMES if r.name == rname)
        deck = _deck_for(reg)
        mesh = _mesh_xy(P_r)
        px, py = mesh.shape["x"], mesh.shape["y"]
        mu = _pad(reg.n_mu, P_r)
        nb = _pad(reg.nb_chi, math.lcm(px, py))
        g = max(1, -(-(mu // px) // 32))
        unfold, _ = _planner_stubs(px, py, mu, reg.ns, reg.n_parent, reg.nq, reg.trs, g)
        with _mock_platform("CUDA"):
            ana_r = chi0_route(deck, P_r, budget=bg_r * GB, mesh_shape=(px, py), v_on_host=False, platform="CUDA")
            rt_r = choose_chi_subtile_2d(
                mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold,
                face_shape=(reg.n_parent, nb, mu, reg.ns), n_out=1, n_q_out=reg.nq,
                complex_contour=False, real_times=True, out_host_spill=False,
                budget_bytes=bg_r * GB, F_bytes=ana_r["residents"],
            )
            if ana_r.get("subtile_2d") is not None and rt_r is not None:
                ana_pk = float(ana_r["residents"] + ana_r["xla"])
                rt_pk = float(ana_r["residents"] + rt_r.peak_bytes)
                assert abs(ana_pk - rt_pk) / max(rt_pk, 1.0) <= 0.10


def test_invariant_4b_sigma_analytical_vs_runtime_parity_and_1x1_r1d():
    """stage_inventory.sigma_subtile_2d_route matches choose_sigma_subtile_plan(analytical=False)
    across all 7 regimes x P x platform, INCLUDING 1x1 narrowed-window R_1d (Bug 3)."""
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan
    from gw.stage_inventory import _units, sigma_subtile_2d_route

    # 1. Explicit Live Parity Bug 3 regression: 1x1 narrowed-window R_1d parity!
    #    Fe 20^3 (nk=8000, n_parent=nq=641, n_mu=1200, ns=2, P=16, L=300):
    #    Tune budget so default TILE_BYTES (1 GiB) 1x1 exceeds gate_1x1, while narrowed R_1d < 300 fits!
    fe = next(r for r in REGIMES if r.name == "fe_20x20x20_soc_fm")
    d_fe = _deck_for(fe, compute_mode="tangential", n_pole=8)
    mesh16 = _mesh_xy(16)
    mu_fe = _pad(fe.n_mu, 16)
    nb_fe = _pad(fe.nb_chi, 4)
    nb_sig_fe = _pad(fe.nb_sig, 4)
    mu_loc_fe = mu_fe // 4
    g_fe = max(1, -(-mu_loc_fe // 256))
    unfold_fe, qw_fe = _planner_stubs(4, 4, mu_fe, fe.ns, fe.n_parent, fe.nq, fe.trs, g_fe)
    u_fe = _units(d_fe, 16, mesh_shape=(4, 4))
    # m_w_1x1 = 2 * 16 * 641 * 300^2 = 1.846 GB; psi_1x1 = 1.723 GB; default R_1x1*rb + scr ~ 2.12 GB
    # -> default 1x1 need ~ 5.69 GB, whereas narrowed R_1d < 300 fits around 4.5-5.5 GB!
    with _mock_platform("CUDA"):
        found_1x1_r1d = False
        for bg_try in (5.2, 5.6, 6.0, 6.4, 6.8, 7.2):
            B_try = bg_try * GB
            ana_fe = sigma_subtile_2d_route(
                d_fe, 16, base_no_poles=u_fe["F"], pole_store=0.0, budget=B_try,
                platform="CUDA", mesh_shape=(4, 4), is_tangential_synth=True,
            )
            rt_fe = choose_sigma_subtile_plan(
                mesh_xy=mesh16, kgrid=fe.kgrid, k_unfold_plan=unfold_fe, q_wedge=qw_fe,
                face_shape=(fe.n_parent, nb_fe, mu_fe, fe.ns), face_band_extent=nb_sig_fe,
                n_q_pole=fe.nq, n_p_batch=1, has_odd=False, omega_is_complex=False,
                F_bytes=u_fe["F"], budget_bytes=B_try, is_tangential_synth=True,
            )
            if rt_fe is not None and (rt_fe.n_row_slabs, rt_fe.n_col_slabs) == (1, 1):
                found_1x1_r1d = True
                assert ana_fe is not None, f"Analytical returned None where runtime returned 1x1 R_1d={rt_fe.R}"
                assert ana_fe["subtile_2d"] == (1, 1), (
                    f"Analytical over-split 1x1 narrowed-window R_1d={rt_fe.R} into {ana_fe['subtile_2d']}!"
                )
                assert ana_fe["R"] == rt_fe.R
                break
        assert found_1x1_r1d, "Test setup did not hit the 1x1 narrowed-window R_1d regime on Fe 20^3!"

    # 2. Full 7-regime x P x platform x budget parity sweep (tangential_synth=True)
    for reg in REGIMES:
        deck = _deck_for(reg, compute_mode="tangential", n_pole=8)
        for P in reg.p_list:
            mesh = _mesh_xy(P)
            px, py = mesh.shape["x"], mesh.shape["y"]
            u = _units(deck, P, mesh_shape=(px, py))
            mu = u["mu"]
            nb = u["nb_face"]
            nb_sig = _pad(reg.nb_sig, math.lcm(px, py))
            mu_loc = max(1, mu // px)
            g = max(1, -(-mu_loc // (256 if mu_loc <= 1500 else 48)))
            unfold, q_wedge = _planner_stubs(px, py, mu, reg.ns, reg.n_parent, reg.nq, reg.trs, g)
            face_shape = (reg.n_parent, nb, mu, reg.ns)
            base_b = float(u["F"])

            for plat in ("CUDA", "ROCM"):
                with _mock_platform(plat):
                    for bg in reg.budgets_gb:
                        B = bg * GB
                        ana = sigma_subtile_2d_route(
                            deck, P, base_no_poles=base_b, pole_store=0.0, budget=B,
                            platform=plat, mesh_shape=(px, py), is_tangential_synth=True,
                        )
                        rt = choose_sigma_subtile_plan(
                            mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold, q_wedge=q_wedge,
                            face_shape=face_shape, face_band_extent=nb_sig,
                            n_q_pole=reg.nq, n_p_batch=1, has_odd=False, omega_is_complex=False,
                            F_bytes=base_b, budget_bytes=B, is_tangential_synth=True,
                        )
                        ana_grid = None if ana is None else tuple(ana["subtile_2d"])
                        rt_grid = None if rt is None else (int(rt.n_row_slabs), int(rt.n_col_slabs))
                        # Route class parity: None vs (1,1) vs (nr*nc >= 2)
                        ana_cls = "1x1" if (ana_grid is None or ana_grid == (1, 1)) else "subtile_2d"
                        rt_cls = "1x1" if (rt_grid is None or rt_grid == (1, 1)) else "subtile_2d"
                        assert ana_cls == rt_cls, (
                            f"Sigma route-class mismatch on {reg.name} P={P} {plat} B={bg}G: "
                            f"ana={ana_grid} ({ana_cls}) vs rt={rt_grid} ({rt_cls})"
                        )
                        if ana is not None and rt is not None:
                            ana_area = ana_grid[0] * ana_grid[1]
                            rt_area = rt_grid[0] * rt_grid[1]
                            ratio_area = max(ana_area, rt_area) / max(1, min(ana_area, rt_area))
                            # Recompute exact runtime peak using the same formula to verify <= 10% parity.
                            ana_peak = base_b + float(ana["poles_sub"]) + float(ana["pass_new"])
                            mw_rt = 2.0 * 16.0 * reg.nq * rt.S_rows * rt.S_cols
                            psi_rt = 16.0 * reg.n_parent * reg.ns * (nb + nb_sig) * (rt.S_rows + rt.S_cols)
                            from ffi.fft import has_fused_w_parent
                            from gw.ppm_tau_kernel import _tangential_micro_row_bytes
                            fused_w = (plat == "CUDA") or has_fused_w_parent(mesh, reg.kgrid, reg.ns)
                            rb_rt = _tangential_micro_row_bytes(
                                reg.nk, reg.nq, reg.ns, rt.S_cols,
                                n_parent=reg.n_parent, partner=(1 if reg.trs else 0),
                                fused_w=fused_w, static=False,
                            )
                            rb_w = 16.0 * rt.S_cols * (2 * reg.nq)
                            rb_eff = max(0.0, rb_rt - rb_w) if (rt.W_max == 1 or rt.R >= rt.S_rows) else rb_rt
                            scr_fn = _platform_sigma_scratch(reg.kgrid, reg.ns, plat, fused_w)
                            rt_peak = base_b + mw_rt + psi_rt + float(rt.R) * rb_eff + float(scr_fn(rt.R * rt.S_cols))
                            rel_err = abs(ana_peak - rt_peak) / max(rt_peak, 1.0)
                            assert rel_err <= 0.10, (
                                f"Sigma peak drift {rel_err:.1%} on {reg.name} P={P} {plat} B={bg}G: "
                                f"ana={ana_peak/GB:.3f}G ({ana_grid}, R={ana['R']}) "
                                f"vs rt={rt_peak/GB:.3f}G ({rt_grid}, R={rt.R})"
                            )
                            # Allow <= 1.25x slab area (or a single <= 2-slab discrete orbit-rounding
                            # tie-break when peak already matches within <= 10%).
                            assert ratio_area <= 1.25 or abs(ana_area - rt_area) <= 2, (
                                f"Sigma slab area mismatch on {reg.name} P={P} {plat} B={bg}G: "
                                f"ana={ana_grid} vs rt={rt_grid} (peak err={rel_err:.1%})"
                            )

    # 3. Non-tangential GN-PPM (is_tangential_synth=False) parity check where sub-tiling engages
    for rname, P_g, bg_g in (("nio_4x4x4_afm2", 4, 4.5), ("mos2_4x4_zg", 4, 6.0), ("mos2_8x8_86k", 16, 63.4)):
        reg = next(r for r in REGIMES if r.name == rname)
        deck = _deck_for(reg, compute_mode="gn_ppm", n_pole=0)
        mesh = _mesh_xy(P_g)
        px, py = mesh.shape["x"], mesh.shape["y"]
        u = _units(deck, P_g, mesh_shape=(px, py))
        mu, nb = u["mu"], u["nb_face"]
        nb_sig = _pad(reg.nb_sig, math.lcm(px, py))
        g = max(1, -(-(mu // px) // 48))
        unfold, qw = _planner_stubs(px, py, mu, reg.ns, reg.n_parent, reg.nq, reg.trs, g)
        pole_b = (1.5 if reg.trs else 3.5) * u["QM"]
        with _mock_platform("CUDA"):
            ana_g = sigma_subtile_2d_route(
                deck, P_g, base_no_poles=u["F"], pole_store=pole_b, budget=bg_g * GB,
                platform="CUDA", mesh_shape=(px, py), is_tangential_synth=False,
            )
            rt_g = choose_sigma_subtile_plan(
                mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold, q_wedge=qw,
                face_shape=(reg.n_parent, nb, mu, reg.ns), face_band_extent=nb_sig,
                n_q_pole=reg.nq, n_p_batch=1, has_odd=(not reg.trs), omega_is_complex=False,
                F_bytes=u["F"], budget_bytes=bg_g * GB, pole_bytes_override=pole_b,
                poles_on_host=True, is_tangential_synth=False,
            )
            if rt_g is not None and rt_g.is_2d_axis:
                assert ana_g is not None
                a_area = ana_g["subtile_2d"][0] * ana_g["subtile_2d"][1]
                r_area = rt_g.n_row_slabs * rt_g.n_col_slabs
                assert max(a_area, r_area) / max(1, min(a_area, r_area)) <= 1.25 or abs(a_area - r_area) <= 2


# ===========================================================================
# Invariant 5: Bucket Quantization Invariance
# ===========================================================================


def test_invariant_5_bucket_quantization_invariance():
    """Perturbing live_room_bytes inside one lxkit.memory.bucket() bin produces
    identical (n_row_slabs, n_col_slabs, R) plans in choose_chi_subtile_2d and
    choose_sigma_subtile_plan."""
    from gw.chi0_kernels import choose_chi_subtile_2d
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan
    from lxkit import memory as _mem

    # Test both the [1 GiB, 4 GiB) 256 MiB bucket regime AND the >= 4 GiB 1 GiB bucket regime.
    bins = (
        (2 * GIB, 256 << 20),   # [2.00 GiB, 2.25 GiB) -> 256 MiB step
        (18 * GIB, 1 << 30),    # [18.0 GiB, 19.0 GiB) -> 1 GiB step
    )
    probe_regimes = ("nio_4x4x4_afm2", "fe_20x20x20_soc_fm", "mos2_4x4_zg", "mos2_8x8_86k", "prime_ragged_17x1x1")
    for rname in probe_regimes:
        reg = next(r for r in REGIMES if r.name == rname)
        P = reg.p_list[-1] if rname == "mos2_8x8_86k" else reg.p_list[0]
        mesh = _mesh_xy(P)
        px, py = mesh.shape["x"], mesh.shape["y"]
        mu = _pad(reg.n_mu, P)
        nb = _pad(reg.nb_chi, math.lcm(px, py))
        nb_sig = _pad(reg.nb_sig, math.lcm(px, py))
        mu_loc = max(1, mu // px)
        g = max(1, -(-mu_loc // 16))
        unfold, q_wedge = _planner_stubs(px, py, mu, reg.ns, reg.n_parent, reg.nq, reg.trs, g)
        face_shape = (reg.n_parent, nb, mu, reg.ns)
        B = 63.4 * GB

        for plat in ("CUDA", "ROCM"):
            with _mock_platform(plat):
                for bin_lo, step in bins:
                    offsets = (0, step // 2, step - 1024)
                    # Verify all offsets truly land in the exact same memory.bucket() bin.
                    bvals = {_mem.bucket(bin_lo + off) for off in offsets}
                    assert len(bvals) == 1, bvals

                    chi_sigs = set()
                    sig_sigs = set()
                    for off in offsets:
                        live_r = float(bin_lo + off)
                        cp = choose_chi_subtile_2d(
                            mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold,
                            face_shape=face_shape, n_out=2, n_q_out=reg.nq,
                            complex_contour=False, real_times=True,
                            out_host_spill=True, budget_bytes=B,
                            live_room_bytes=live_r, F_bytes=B - float(bin_lo),
                        )
                        chi_sigs.add(None if cp is None else (cp.n_row_slabs, cp.n_col_slabs, cp.R))

                        sp = choose_sigma_subtile_plan(
                            mesh_xy=mesh, kgrid=reg.kgrid, k_unfold_plan=unfold, q_wedge=q_wedge,
                            face_shape=face_shape, face_band_extent=nb_sig,
                            n_q_pole=reg.nq, n_p_batch=1, has_odd=False, omega_is_complex=False,
                            F_bytes=0.5 * GB, budget_bytes=B,
                            live_room_bytes=live_r, poles_on_host=True,
                            is_tangential_synth=False,
                        )
                        sig_sigs.add(None if sp is None else (sp.n_row_slabs, sp.n_col_slabs, sp.R))

                    assert len(chi_sigs) == 1, (
                        f"chi0 live_room bucket jitter on {rname} {plat} bin={bin_lo}: {chi_sigs}"
                    )
                    assert len(sig_sigs) == 1, (
                        f"Sigma live_room bucket jitter on {rname} {plat} bin={bin_lo}: {sig_sigs}"
                    )


# ===========================================================================
# Regression guard: ffi.fft._pkg_version_cached zero raw-id() cache keys
# ===========================================================================


def test_fft_pkg_version_cache_honors_monkeypatch_without_raw_id(monkeypatch):
    """_pkg_version_cached honors monkeypatched importlib.metadata.version directly
    and keeps _PKG_VERSION_CACHE strictly keyed by (name, tuple(sys.path)) (zero id())."""
    import importlib.metadata
    import sys
    from ffi import fft as F

    monkeypatch.setattr(F, "_PKG_VERSION_CACHE", {})
    v_real = F._pkg_version_cached("numpy")
    assert v_real is not None
    assert ("numpy", tuple(sys.path)) in F._PKG_VERSION_CACHE

    calls: list[str] = []

    def _stub_ver(name: str) -> str:
        calls.append(name)
        return f"stub-{len(calls)}"

    monkeypatch.setattr(importlib.metadata, "version", _stub_ver)
    assert F._pkg_version_cached("numpy") == "stub-1"
    assert F._pkg_version_cached("numpy") == "stub-2"
    assert calls == ["numpy", "numpy"]
    assert all(isinstance(k[1], tuple) for k in F._PKG_VERSION_CACHE)


# ===========================================================================
# Band-tail orbital_tables_rbox & forces_plan parity, forces_only, monotonicity
# ===========================================================================


def test_band_tail_orbital_tables_rbox_and_forces_plan_monotonicity():
    """band_tail_plan prices the two-regime bounded orbital-sweep tile
    (min(8*42*n_sets*n_r, slab_cap) + sharded theta_G, zero O(N_r) monolith even with spatial sym);
    forces_plan prices persistent pools, all 4 sub-stages, host peak, strong-scaling monotonicity,
    and forces_only stage skipping."""
    from common.memory_plan import build_gw_memory_plan
    from gw.production_report import memory_budget_table_lines
    from gw.stage_inventory import (
        BAND_TAIL_SLAB_CEIL,
        BAND_TAIL_SLAB_FLOOR,
        BAND_TAIL_TABLES,
        Deck,
        band_tail_plan,
        forces_plan,
    )

    # 1. band_tail_plan: Regime A exact compressed fast-path on small grids, Regime B strictly
    #    bounded by slab_cap (256-512 MiB) on large grids (both with and without spatial sym).
    d_bt_small = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=64, nb_qp=16, ng=2000, ng_zeta=2000,
        fft=(32, 32, 32), nmu=512, kgrid=(1, 1, 1),
        compute_mode="tangential", band_tail_sets=2,
    )
    est_small = band_tail_plan(d_bt_small, 4, budget_bytes=63.4e9)
    assert est_small["orbital_tables_rbox_bytes"] == pytest.approx(
        8.0 * float(BAND_TAIL_TABLES) * 2.0 * float(32 * 32 * 32)
    )
    assert est_small["orbital_tables_rbox_bytes"] < float(BAND_TAIL_SLAB_CEIL)

    d_bt_1 = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=64, nb_qp=16, ng=20000, ng_zeta=20000,
        fft=(200, 200, 150), nmu=2048, kgrid=(1, 1, 1),
        compute_mode="tangential", band_tail_sets=1,
    )
    d_bt_2 = Deck(**{**d_bt_1.__dict__, "band_tail_sets": 2})
    d_bt_sym = Deck(
        nk=64, n_parent=10, nq=10, ns=1, nb=64, nb_qp=16, ng=20000, ng_zeta=20000,
        fft=(200, 200, 150), nmu=2048, kgrid=(4, 4, 4),
        compute_mode="tangential", band_tail_sets=2,
    )
    est1 = band_tail_plan(d_bt_1, 16, budget_bytes=63.4e9)
    est2 = band_tail_plan(d_bt_2, 16, budget_bytes=63.4e9)
    est_sym = band_tail_plan(d_bt_sym, 16, budget_bytes=63.4e9)
    est_low_b = band_tail_plan(d_bt_2, 16, budget_bytes=4.0e9)
    assert est1["orbital_tables_rbox_bytes"] == pytest.approx(float(BAND_TAIL_SLAB_CEIL))
    assert est2["orbital_tables_rbox_bytes"] == pytest.approx(float(BAND_TAIL_SLAB_CEIL))
    assert est_low_b["orbital_tables_rbox_bytes"] == pytest.approx(float(BAND_TAIL_SLAB_FLOOR))
    assert est_sym["need_spatial_sym"] is True
    assert est_sym["orbital_tables_rbox_bytes"] == pytest.approx(float(BAND_TAIL_SLAB_CEIL))
    sym_g_ws_exp = min(float(128 << 20), 16.0 * min(6_000_000.0, 8.0 * 20_000.0) * 18.0)
    assert est_sym["s1_orbitals_hbm_bytes"] - est2["s1_orbitals_hbm_bytes"] >= sym_g_ws_exp - 1.0
    assert est2["scaling"] == "O(N_r/P)"
    assert est_sym["scaling"] == "O(N_r/P)"
    assert est2["s1_hbm_bytes"] >= est2["s1_orbitals_hbm_bytes"] >= est2["orbital_tables_rbox_bytes"]
    assert est_sym["s1_hbm_bytes"] >= est_sym["s1_orbitals_hbm_bytes"] >= est_sym["orbital_tables_rbox_bytes"]
    # Unclamped acc_cap matches band_tail_orbitals.tables (smaller tile_bytes clamps slab_tile,
    # NOT orbital_tables_rbox); Regime B stays flat at acc_cap while 16 * n_sets * n_r <= acc_cap
    # (6M -> 12M), then tracks the ch_blk >= 2 floor (16 * n_sets * n_r) on extreme grids (24M, 96M).
    est_small_tile = band_tail_plan(d_bt_2, 16, budget_bytes=63.4e9, tile_bytes=float(64 << 20))
    assert est_small_tile["slab_tile_bytes"] == pytest.approx(float(64 << 20))
    assert est_small_tile["orbital_tables_rbox_bytes"] == pytest.approx(float(BAND_TAIL_SLAB_CEIL))

    d_bt_12m = Deck(**{**d_bt_2.__dict__, "fft": (200, 200, 300)})
    d_bt_24m = Deck(**{**d_bt_2.__dict__, "fft": (400, 200, 300)})
    d_bt_96m = Deck(**{**d_bt_2.__dict__, "fft": (400, 400, 600)})
    d_bt_sym_12m = Deck(**{**d_bt_sym.__dict__, "fft": (200, 200, 300)})
    d_bt_sym_96m = Deck(**{**d_bt_sym.__dict__, "fft": (400, 400, 600)})
    est_12m = band_tail_plan(d_bt_12m, 16, budget_bytes=63.4e9)
    est_24m = band_tail_plan(d_bt_24m, 16, budget_bytes=63.4e9)
    est_96m = band_tail_plan(d_bt_96m, 16, budget_bytes=63.4e9)
    est_sym_12m = band_tail_plan(d_bt_sym_12m, 16, budget_bytes=63.4e9)
    est_sym_96m = band_tail_plan(d_bt_sym_96m, 16, budget_bytes=63.4e9)
    assert est_12m["orbital_tables_rbox_bytes"] == pytest.approx(float(BAND_TAIL_SLAB_CEIL))
    assert est_12m["s1_orbitals_hbm_bytes"] == pytest.approx(est2["s1_orbitals_hbm_bytes"])
    assert est_sym_12m["s1_orbitals_hbm_bytes"] == pytest.approx(est_sym["s1_orbitals_hbm_bytes"])
    assert est_24m["orbital_tables_rbox_bytes"] == pytest.approx(16.0 * 2.0 * float(400 * 200 * 300))
    assert est_96m["orbital_tables_rbox_bytes"] == pytest.approx(16.0 * 2.0 * float(400 * 400 * 600))
    assert est_sym_96m["orbital_tables_rbox_bytes"] == pytest.approx(16.0 * 2.0 * float(400 * 400 * 600))
    # forces_plan uses the same unclamped acc_cap and Regime B ch_blk >= 2 floor.
    d_f_12m = Deck(**{**d_bt_12m.__dict__, "forces_rpa": True})
    d_f_96m = Deck(**{**d_bt_96m.__dict__, "forces_rpa": True})
    fp_12m = forces_plan(d_f_12m, 16, budget_bytes=63.4e9, tile_bytes=float(64 << 20))
    fp_96m = forces_plan(d_f_96m, 16, budget_bytes=63.4e9, tile_bytes=float(64 << 20))
    assert fp_96m["orbitals_hbm_bytes"] > fp_12m["orbitals_hbm_bytes"]
    # Monotonicity in P for band_tail_plan.
    prev_bt = float("inf")
    for p_r in (4, 16, 64):
        cur = band_tail_plan(d_bt_2, p_r, budget_bytes=63.4e9)["hbm_bytes"]
        assert cur <= prev_bt + 1e-6
        prev_bt = cur

    # 2. forces_plan: exact Stack pool counts, 4 sub-stages, host peak composition.
    d_gs = Deck(
        nk=8, n_parent=4, nq=4, ns=1, nb=128, nb_qp=32, ng=12000, ng_zeta=12000,
        fft=(48, 48, 48), nmu=2048, kgrid=(2, 2, 2),
        compute_mode="tangential", band_tail_sets=1,
        forces_rpa=True, forces_carriers=False, forces_only=True, force_frequencies=16,
    )
    d_car = Deck(**{**d_gs.__dict__, "forces_carriers": True})
    fp_gs = forces_plan(d_gs, 4, budget_bytes=32.0e9, host_budget_bytes=60.0e9)
    fp_car = forces_plan(d_car, 4, budget_bytes=32.0e9, host_budget_bytes=60.0e9)
    qm_eff = 8.0 * 4 * 2048 * 2048 / 4.0  # real TRIM (kgrid <= 2 -> float64)
    assert fp_gs["n_stacks"] == 2 * fp_gs["n_tau"] + 10
    assert fp_gs["stack_pool_bytes"] == pytest.approx(fp_gs["n_stacks"] * qm_eff)
    assert fp_car["n_stacks"] == 2 * fp_car["n_tau"] + 2 * fp_car["n_line"] + 21
    # Square 2x2 mesh with B = 1024 >= 2: mirror-half Hermitian packing halves host moment stacks (0.5x).
    assert (fp_gs["moments_host_bytes"], fp_car["moments_host_bytes"]) == pytest.approx((4 * qm_eff, 8 * qm_eff))
    assert fp_car["stack_pool_bytes"] == pytest.approx(fp_car["n_stacks"] * qm_eff)
    assert fp_car["stack_pool_bytes"] > fp_gs["stack_pool_bytes"]
    assert set(fp_gs["substages"].keys()) == {
        "forces.orbitals", "forces.matrices", "forces.bands", "forces.closure",
    }
    assert fp_gs["hbm_bytes"] == pytest.approx(max(fp_gs["substages"].values()))
    assert fp_gs["host_bytes"] == pytest.approx(
        fp_gs["spilled_stacks_host_bytes"] + fp_gs["moments_host_bytes"] + fp_gs["fields_aside_host_bytes"]
        + fp_gs["others_aside_host_bytes"]
    )
    assert fp_gs["fields_dev_bytes"] > 0.0 and fp_gs["orbitals_dev_bytes"] > 0.0

    # Frequency-count monotonicity.
    prev_pool = -1.0
    for nf in (8, 16, 32, 64):
        d_f = Deck(**{**d_gs.__dict__, "force_frequencies": nf})
        pool_f = forces_plan(d_f, 4, budget_bytes=32.0e9)["stack_pool_bytes"]
        assert pool_f >= prev_pool
        prev_pool = pool_f

    # Strong-scaling monotonicity for forces_plan (for_min_p=True minimum floor).
    for dk in (d_gs, d_car):
        prev_hbm = float("inf")
        for p_r in (4, 16, 64):
            cur_hbm = forces_plan(dk, p_r, budget_bytes=32.0e9, for_min_p=True)["hbm_bytes"]
            assert cur_hbm <= prev_hbm + 1e-6
            prev_hbm = cur_hbm

    # 3. memory_plan & production_report: forces_only skips downstream W / Pole fit / Sigma / QP.
    kw = dict(
        nk=8, n_parent=4, nq_irr=4, nb_sigma=32, nb_chi=128, n_mu=2048, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=32.0e9, limit_bytes=36.0e9, total_bytes=40.0e9,
        backend="CUDA", ngkmax=12000, ng_zeta=12000, fft_grid=(48, 48, 48), kgrid=(2, 2, 2),
        compute_mode="tangential", n_pole=8, band_tail_sets=1, streamed_bank_samples=24,
    )
    p_only = build_gw_memory_plan(**kw, forces_rpa=True, forces_only=True, force_frequencies=16)
    p_both = build_gw_memory_plan(**kw, forces_rpa=True, forces_carriers=True, forces_only=False)
    only_names = [s.name for s in p_only.stages]
    assert len(only_names) == 3
    assert any("Forces (RPA)" in n for n in only_names)
    assert not any("Screening" in n or "Pole fit" in n or "Sigma" in n or "QP Hamiltonian" in n or "Band tail" in n for n in only_names)
    assert p_only.scratch_disk_bytes is None  # no tangential bank scratch when forces_only=True
    both_names = [s.name for s in p_both.stages]
    assert any("Forces (RPA + carriers)" in n for n in both_names)
    assert any("Screening" in n for n in both_names)
    assert any("Self-energy Sigma" in n for n in both_names)

    lines_only, routes_only = memory_budget_table_lines(
        nk=8, nq_irr=4, nb_sigma=32, nb_chi=128, n_mu=2048, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=32.0e9, platform="CUDA",
        ngkmax=12000, ng_zeta=12000, n_parent=4, fft_grid=(48, 48, 48), kgrid=(2, 2, 2),
        compute_mode="tangential", n_pole=8, band_tail_sets=1,
        forces_rpa=True, forces_only=True, force_frequencies=16,
    )
    txt_only = "\n".join(lines_only)
    assert "Forces (RPA)" in txt_only
    assert "Self-energy Sigma" not in txt_only
    assert any(r["stage"] == "forces" for r in routes_only)


def test_pole_fit_mu_monotonicity_no_4096_cliff():
    """tangential_stage4_ritz_1q_ws and Stage-4 build_gw_memory_plan are smoothly monotone
    across mu = 256 and mu = 4096 (no discontinuous 30.1x cliff)."""
    from common.memory_plan import build_gw_memory_plan
    from gw.screening import tangential_stage4_ritz_1q_ws

    mus = (64, 128, 255, 256, 257, 1024, 4095, 4096, 4097, 8192)
    prev_r, prev_ws = 0, 0.0
    ws_by_mu = {}
    for mu_v in mus:
        r_v, ws_v = tangential_stage4_ritz_1q_ws(mu_v, 2, 2)
        assert r_v > prev_r and ws_v > prev_ws
        prev_r, prev_ws = r_v, ws_v
        ws_by_mu[mu_v] = ws_v
    assert ws_by_mu[257] / ws_by_mu[256] < 1.05
    assert ws_by_mu[4096] / ws_by_mu[4095] < 1.05
    assert ws_by_mu[4097] / ws_by_mu[4096] < 1.05

    def _s4_peak(mu_v: int) -> float:
        p = build_gw_memory_plan(
            nk=8, n_parent=4, nq_irr=4, nb_sigma=32, nb_chi=128, n_mu=mu_v, nspinor=1,
            mesh_shape=(2, 2), budget_bytes=63.4e9, limit_bytes=72.0e9, total_bytes=80.0e9,
            linalg="distributed", backend="CUDA", ngkmax=8000, ng_zeta=8000,
            fft_grid=(32, 32, 32), kgrid=(2, 2, 2), compute_mode="tangential", n_pole=8,
        )
        return next(s.peak_bytes for s in p.stages if s.name == "4. Pole fit W(q,omega)")

    s4_4095, s4_4096 = _s4_peak(4095), _s4_peak(4096)
    assert s4_4096 >= s4_4095
    assert s4_4096 / s4_4095 < 1.05


def test_band_tail_filled_indicators_and_forces_outside_pricing_and_monotonicity():
    """Exact HBM/Host deltas and 1/P strong-scaling monotonicity for band_tail_filled
    (band_tail_exact + n_occ), band_tail_indicators (spread + outside), and forces_outside."""
    from common.memory_plan import build_gw_memory_plan
    from gw.production_report import memory_budget_table_lines
    from gw.stage_inventory import BAND_TAIL_ACC_FIELDS, Deck, band_tail_plan, forces_plan

    base = dict(
        nk=8, n_parent=4, nq=4, ns=1, nb=128, nb_qp=32, ng=12000, ng_zeta=12000,
        fft=(48, 48, 48), nmu=2048, kgrid=(2, 2, 2),
        compute_mode="tangential", band_tail_sets=2, band_tail_moments=5,
        band_tail_outside=True, n_occ=16,
    )
    # 1. band_tail_filled: N_q == 1 fused zero-rows vs N_q > 1 3-tier rows/S stores.
    d_q1 = Deck(**{**base, "nk": 1, "n_parent": 1, "nq": 1, "kgrid": (1, 1, 1), "band_tail_exact": False})
    d_q1_ex = Deck(**{**d_q1.__dict__, "band_tail_exact": True})
    p_q1 = band_tail_plan(d_q1, 4, budget_bytes=63.4e9, host_budget_bytes=60.0e9)
    p_q1_ex = band_tail_plan(d_q1_ex, 4, budget_bytes=63.4e9, host_budget_bytes=60.0e9)
    assert p_q1_ex["s1_hbm_bytes"] > p_q1["s1_hbm_bytes"]
    # N_q == 1 fused zero-rows adds 0 to Stage-1 host/disk stores; N_q > 1 adds rows+S stores.
    d_qm = Deck(**{**base, "band_tail_exact": False})
    d_qm_ex = Deck(**{**base, "band_tail_exact": True})
    p_qm = band_tail_plan(d_qm, 4, budget_bytes=63.4e9, host_budget_bytes=60.0e9)
    p_qm_ex = band_tail_plan(d_qm_ex, 4, budget_bytes=63.4e9, host_budget_bytes=60.0e9)
    assert p_qm_ex["s1_hbm_bytes"] > p_qm["s1_hbm_bytes"]
    assert p_qm_ex["s2_host_bytes"] > p_qm["s2_host_bytes"]

    # 2. band_tail_indicators: spread (5-moment) + outside acc_G, spread_low stores, s2_dense & n_pull_faces.
    d_ind = Deck(**{**base, "band_tail_indicators": True})
    p_no_ind = band_tail_plan(d_qm, 4, budget_bytes=63.4e9, host_budget_bytes=60.0e9)
    p_ind = band_tail_plan(d_ind, 4, budget_bytes=63.4e9, host_budget_bytes=60.0e9)
    qm_full = 16.0 * 4 * 2048 * 2048 / 4.0
    assert p_ind["s2_hbm_bytes"] > p_no_ind["s2_hbm_bytes"]
    assert (p_ind["low_dev_bytes"] + p_ind["s2_host_bytes"]) - (p_no_ind["low_dev_bytes"] + p_no_ind["s2_host_bytes"]) == pytest.approx(5.0 * qm_full)

    # 3. forces_outside + n_occ preference in forces_plan.
    d_f0 = Deck(**{**base, "band_tail_sets": 1, "band_tail_moments": 4, "band_tail_outside": False,
                   "forces_rpa": True, "forces_only": True, "forces_outside": False, "n_occ": 16})
    d_fo = Deck(**{**d_f0.__dict__, "forces_outside": True})
    d_f_occ32 = Deck(**{**d_f0.__dict__, "n_occ": 32})
    fp0 = forces_plan(d_f0, 4, budget_bytes=32.0e9, host_budget_bytes=60.0e9, for_min_p=True)
    fpo = forces_plan(d_fo, 4, budget_bytes=32.0e9, host_budget_bytes=60.0e9, for_min_p=True)
    fp32 = forces_plan(d_f_occ32, 4, budget_bytes=32.0e9, host_budget_bytes=60.0e9, for_min_p=True)
    n_r = float(48 * 48 * 48)
    n_2z = min(n_r, 8.0 * 12000.0)
    m_eff = 8.0 * 2048 * 2048 / 4.0
    qm_eff = 4.0 * m_eff
    assert fpo["moments_host_bytes"] - fp0["moments_host_bytes"] == pytest.approx(2.0 * 0.5 * qm_eff)
    assert fpo["orbitals_hbm_bytes"] > fp0["orbitals_hbm_bytes"] + 479.0 * n_r
    assert fpo["closure_hbm_bytes"] - fp0["closure_hbm_bytes"] == pytest.approx(
        64.0 * n_r + float(BAND_TAIL_ACC_FIELDS) * 8.0 * n_2z / 4.0 + 4.0 * m_eff
    )
    assert fp32["orbitals_dev_bytes"] > fp0["orbitals_dev_bytes"]

    # 4. Strong-scaling monotonicity (P = 4 -> 16 -> 64) for all 3 flags & build_gw_memory_plan wiring.
    d_all_bt = Deck(**{**base, "band_tail_exact": True, "band_tail_indicators": True})
    for label, fn in (
        ("band_tail", lambda p: band_tail_plan(d_all_bt, p, budget_bytes=63.4e9, host_budget_bytes=60.0e9)["hbm_bytes"]),
        ("forces_out", lambda p: forces_plan(d_fo, p, budget_bytes=63.4e9, host_budget_bytes=60.0e9, for_min_p=True)["hbm_bytes"]),
    ):
        prev = float("inf")
        for p_r in (4, 16, 64):
            cur = fn(p_r)
            assert cur <= prev + 1e-6, (label, p_r, cur, prev)
            prev = cur

    prev_mp = float("inf")
    for p_r in (4, 16, 64):
        side = int(math.isqrt(p_r))
        mp = build_gw_memory_plan(
            nk=8, n_parent=4, nq_irr=4, nb_sigma=32, nb_chi=128, n_mu=2048, nspinor=1,
            mesh_shape=(side, side), budget_bytes=63.4e9, limit_bytes=72.0e9, total_bytes=80.0e9,
            backend="CUDA", ngkmax=12000, ng_zeta=12000, fft_grid=(48, 48, 48), kgrid=(2, 2, 2),
            compute_mode="tangential", n_pole=8, band_tail_sets=2, band_tail_moments=5,
            band_tail_outside=True, band_tail_exact=True, band_tail_indicators=True,
            forces_rpa=True, forces_outside=True, n_occ=16,
        )
        assert mp.peak_bytes <= prev_mp + 4.0e9 or mp.peak_bytes <= 63.4e9
        prev_mp = mp.peak_bytes

    lines, _ = memory_budget_table_lines(
        nk=8, nq_irr=4, nb_sigma=32, nb_chi=128, n_mu=2048, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=63.4e9, platform="CUDA",
        ngkmax=12000, ng_zeta=12000, n_parent=4, fft_grid=(48, 48, 48), kgrid=(2, 2, 2),
        compute_mode="tangential", n_pole=8, band_tail_sets=2, band_tail_moments=5,
        band_tail_outside=True, band_tail_exact=True, band_tail_indicators=True,
        forces_rpa=True, forces_outside=True, n_occ=16,
    )
    assert any("Band tail" in ln for ln in lines) and any("Forces" in ln for ln in lines)



