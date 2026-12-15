"""The GN-PPM GW stage inventory: every stage's per-rank device bytes from the deck's sizes.

No device and no compile: a stage is the residents the driver holds when it opens
(``operands``) plus its own transient (``xla``), as :class:`lxkit.memory.Price` rows.
Transients come from the runtime's own price functions where one exists:

- ζ μ-batch loop: :func:`gw.gflat_memory_model.plan_zeta_route_g` (its smallest
  configuration; the loop fills the budget above it),
- V(q): :func:`gw.v_q_g_flat.vq_tile_bytes`,
- W Dyson: :func:`gw.w_isdf.dyson_route_prices` (the admission's two routes; the
  distributed one with cuSOLVERMp's LU workspace, :func:`gw.w_isdf.dyson_lu_workspace`),
- Σ_x and Σ τ: :func:`gw.ppm_tau_kernel.sigma_row_plan` / :func:`sigma_pass_bytes`
  (the row passes the kernel books).

The rest are the arrays the stage allocates, read off ``LORRAX_MEMORY_TRACE`` on
MoS₂/hBN (148 atoms, spinor, N_μ 16320, P = 4) and cited per term.  The
calibration (predicted against measured stage peaks, MoS₂/hBN N_μ 3264-16320 at
P = 4 and Cr:Al₂O₃ N_μ 23700 at P = 16) is ``tests/test_stage_inventory_calibration.py``.

Units, per rank (complex128): ``M = 16 μ²/P`` one face tile, ``QM`` the stored q
wedge of them, ``F = 2·16·n_par·n_b·n_s·μ/P`` the two centroid faces ψ(μ),
``ΨG = 16·n_par·n_b·n_s·N_G/P`` the conj ψ(G) slice the ζ fit holds.
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

from lxkit import memory

C16 = 16.0
GB = 1e9
#: A100-80GB (docs/architecture/memory-model.md "The rule"): local and distributed budgets.
BUDGET = {"local": 66.35 * GB, "distributed": 63.4 * GB}
#: Frontier MI250X GCD planning budget (68.70 GB total -> 60.18 GB BFC limit -> 48.99 GB
#: after reserve, with distributed_context already withheld in pool_reservation).
ROCM_BUDGET = 48.99 * GB
#: lxkit.legs CUDA distributed context (cuSOLVERMp/NCCL), outside the pool.
CONTEXT = 3.6 * GB
#: lxkit.legs CUDA second_context: 0.0 (all cuSOLVERMp callers share one row-major grid).
SECOND_CONTEXT = 0.0
#: A100 opt-in shared memory per block: the mathdx mode-7 single arm (no run-time scratch).
OPTIN_SMEM = 166912
#: Host bytes per rank beside the Z store: MoS2/hBN N_mu 3264-16320 at P = 4 measured
#: 5.7-8.8 GB/rank above it (the process, the psi(G) read staging); the CUDA planner's
#: host share is 0.8 of a Perlmutter GPU node's 256 GB over its 4 ranks, while ROCm/Frontier
#: uses 0.8 of a 512 GiB node over its 8 GCDs (~54.98 GB/rank).
HOST_BASE, HOST_SHARE = 9e9, 0.8 * 256e9 / 4
ROCM_HOST_SHARE = 0.8 * 512.0 * (1024.0 ** 3) / 8.0


def host_share_for_platform(platform: str = "CUDA") -> float:
    """Default per-rank host RAM share for ``platform`` (Frontier 8-GCD vs Perlmutter 4-GPU)."""
    if str(platform or "CUDA").strip().upper() == "ROCM":
        return float(ROCM_HOST_SHARE)
    return float(HOST_SHARE)


def default_budget_for_platform(
    platform: str = "CUDA", linalg: str = "auto", *, ranks: int | None = None,
) -> float:
    """Default per-rank device planning budget for ``platform``, ``linalg``, and ``ranks``."""
    from lxkit import leg_for_platform
    plat_u = str(platform or "CUDA").strip().upper()
    layout = str(linalg or "auto").strip().lower()
    if plat_u == "ROCM":
        base = float(ROCM_BUDGET)
        leg_key = "ROCM"
        peer_linalg = "distributed"
    else:
        base = float(BUDGET["distributed"] if layout == "distributed" else BUDGET["local"])
        leg_key = "CUDA" if plat_u == "CUDA" else ("cpu" if plat_u == "CPU" else plat_u)
        peer_linalg = "distributed" if layout == "distributed" else "local"
    if ranks is None or int(ranks) <= 4 or plat_u == "CPU":
        return base
    leg = leg_for_platform(leg_key)
    if not getattr(leg, "accelerator", False):
        return base
    peer_out = float(memory._peer_outside_bytes(leg, peer_linalg, ranks=int(ranks)))
    reserve = float(getattr(leg, "memory_reserve", 0.0) or 0.0)
    return max(0.0, base - peer_out * (1.0 - reserve))


@dataclasses.dataclass(frozen=True)
class Deck:
    """The sizes a GN-PPM charge run allocates by (all counts as the run pads them).

    ``nk`` full-zone k; ``n_parent`` stored ψ parents (IBZ k); ``nq`` stored q wedge;
    ``nb`` sum bands (ζ fit, χ₀, Σ); ``nb_qp`` QP matrix bands (Σ's projection
    extent and the bands Σ Hartree boxes); ``ng`` ψ sphere
    (ngkmax); ``fft`` the density grid; ``nmu`` centroids; ``trs`` time reversal
    used (antiunitary Green rows in Σ).  ``hartree_unchunked``: the density scan
    before 2410aa812 boxed every local band at once (reports older than it).  ``sys_dim``
    2: a slab (2D truncated Coulomb; ``lr_channels`` is skinny linear ``(Q, n_L, mu)``,
    so ``nV = 1``).  ``validation_width``: q per
    program of the all-q Coulomb validation; ``"auto"`` uses the Wave 22 width-1 scan
    (:func:`validation_width`).
    ``n_pole``: the tangential store's pole columns per q (``Kmax``; 0: GN-PPM only).
    ``tangential_route``: ``"auto"``, the Σ schedule's own choice (replicated pole columns
    where they fit, else the face panels); ``"face"`` or ``"axis"`` holds it there.
    ``compute_mode``: GW self-energy ansatz (``"gn_ppm"``, ``"hl_ppm"``, ``"cohsex"``,
    ``"mpa"``, ``"tangential"``, ``"x_only"``).  ``persist_w0``: whether ``W0_qmunu`` is
    written to the ISDF tensor file.  ``write_zeta_file``: whether ``tmp/zeta_q.h5`` is
    written (post-W21 ``af81f6017`` can skip it while retaining the tensor file).
    ``ng_zeta``: ζ(G) sphere G-count (``None`` falls back to ``ng``)."""
    nk: int
    n_parent: int
    nq: int
    ns: int
    nb: int
    nb_qp: int
    ng: int
    fft: tuple
    nmu: int
    kgrid: tuple = (1, 1, 1)
    trs: bool = True
    sys_dim: int = 3
    validation_width: int | str = "auto"
    n_pole: int = 0
    hartree_unchunked: bool = False
    tangential_route: str = "auto"
    compute_mode: str = "gn_ppm"
    persist_w0: bool = True
    write_zeta_file: bool = True
    ng_zeta: int | None = None
    screening_diagrams: str = "w_rpa"
    nb_zeta_left: int | None = None
    bispinor: bool = False


def _pad(n: int, p: int) -> int:
    return -(-int(n) // int(p)) * int(p)


def _mesh(P: int) -> tuple[int, int]:
    px = int(math.isqrt(int(P)))
    return px, int(P) // px


def _mesh_shape(P: int, mesh_shape: tuple[int, int] | None = None) -> tuple[int, int]:
    if mesh_shape is not None:
        return max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    return _mesh(P)


def _platform_contexts(
    platform: str = "CUDA", *, ranks: int | None = None,
) -> tuple[float, float]:
    """``(distributed_context, second_context)`` bytes per rank for ``platform`` and ``ranks``."""
    from lxkit import leg_for_platform
    key = str(platform or "CUDA").strip()
    if key.upper() in ("CUDA", "ROCM"):
        key = key.upper()
    elif key.lower() == "cpu":
        key = "cpu"
    leg = leg_for_platform(key)
    if not getattr(leg, "accelerator", False):
        return 0.0, 0.0
    ctx1 = float(getattr(leg, "distributed_context", (0.0, ""))[0] or 0.0)
    ctx2 = float(getattr(leg, "second_context", (0.0, ""))[0] or 0.0)
    if ranks is not None and int(ranks) > 4:
        peer_prov = (
            float(memory._peer_outside_bytes(leg, "distributed", ranks=int(ranks)))
            - float(memory._peer_outside_bytes(leg, "local", ranks=int(ranks)))
        )
        ctx1 += max(0.0, peer_prov)
    return ctx1, ctx2


def _units(d: Deck, P: int, *, mesh_shape: tuple[int, int] | None = None) -> dict:
    px, py = _mesh_shape(P, mesh_shape)
    face_div = math.lcm(px, py)
    mu = _pad(d.nmu, P)
    nb_face = _pad(d.nb, face_div)
    nb_g = _pad(d.nb, P)
    single_face = ((not bool(getattr(d, "bispinor", False))) and int(d.ns) != 4 and px == py)
    M = C16 * mu * mu / P
    F1 = C16 * d.n_parent * nb_face * d.ns * mu / P
    n_faces = 1 if single_face else 2
    return dict(mu=mu, nb=nb_face, nb_face=nb_face, nb_g=nb_g,
                M=M, QM=d.nq * M, n2=C16 * mu * mu,
                F=n_faces * F1, F1=F1, n_faces=n_faces, single_face=single_face,
                PsiG=C16 * d.n_parent * nb_g * d.ns * d.ng / P)


#: The all-q Coulomb validation's program per q (Wave 22 gw_init._canonical_coulomb_stats:
#: width-1 lax.scan over q holding ~3 M temporary per rank).
VALIDATION_PER_Q = 3


def validation_width(d: Deck, P: int, *, budget: float | None = None) -> int:
    """q per program of the all-q Coulomb validation: ``d.validation_width``, or under ``"auto"``
    the Wave 22 width-1 scan (``1``)."""
    del P, budget
    if d.validation_width != "auto":
        return int(d.validation_width)
    return 1


def chi0_route(d: Deck, P: int, *, budget: float | None = None,
               tile_bytes: int | None = None,
               mesh_shape: tuple[int, int] | None = None,
               v_on_host: bool = False,
               platform: str = "CUDA") -> dict:
    """χ₀'s sum-band layout and its bytes (subtile_stream.prepare_green_operands, the fused minimax
    kernel w_isdf._get_chi_minimax_kernel_fused), per rank.

    ``axis`` band-completes both centroid faces once per call (green_operand_program): the left
    ψ rows (nk, μ, s, n) on X alone, F/2 · py, and the right ones on Y alone, F/2 · px, so the
    banks are (px + py)/2 · F (2 F on 2x2, 6 F on 6x6).  The consumer holds the IBZ-sliced
    ``[nq, μ, μ]`` accumulator on the face (``QM``) and one row-pass window (plan_windows: rows
    near TILE_BYTES of the kernel's row_bytes, every local row where they fit).  The run takes
    ``axis`` where banks and consumer fit the room beside V(q) (or just faces when ``v_on_host``),
    else ``face``, which borrows canonical ``psi_nmu`` directly (``face_raw_b=True``, zero full-F
    copy)."""
    from ffi.fft import (
        chi_unfold_scratch_bytes,
        kdft_kbox_chi_refusal,
        kdft_kbox_chi_scratch_bytes,
        kdft_refusal,
    )
    from gw.subtile_stream import select_subtile_2d_grid
    from runtime.tiles import TILE_BYTES
    u = _units(d, P, mesh_shape=mesh_shape)
    px, py = _mesh_shape(P, mesh_shape)
    lim = default_budget_for_platform(platform, "local", ranks=P) if budget is None else float(budget)
    tile = float(TILE_BYTES) if tile_bytes is None else float(tile_bytes)
    plat_u = str(platform or "CUDA").strip().upper()
    mu, nb = u["mu"], u["nb"]
    mu_loc = max(1, mu // px)
    nu = max(1, mu // py)

    def _chi0_scratch_for(r_rows: int, s_nu: int) -> float:
        tile_b = int(C16 * d.n_parent * d.ns * d.ns * int(r_rows) * int(s_nu))
        if plat_u == "CUDA":
            return float(chi_unfold_scratch_bytes(d.kgrid, d.ns, tile_b, optin=OPTIN_SMEM))
        if plat_u == "ROCM":
            if kdft_kbox_chi_refusal(d.kgrid, d.ns) == "":
                return float(kdft_kbox_chi_scratch_bytes(d.kgrid, d.ns, tile_b))
            if kdft_refusal(d.kgrid) != "":
                return float(chi_unfold_scratch_bytes(d.kgrid, d.ns, tile_b, optin=0))
        return 0.0

    # w_isdf._get_chi_minimax_kernel_fused row_bytes: two parent Greens (GN-PPM's real τ), one
    # output's χ_R and its transform, and the window's ψ row.
    row = C16 * (2 * d.n_parent * d.ns * d.ns * nu + 2 * d.nk * nu + d.n_parent * d.ns * nb)
    window = min(tile, mu_loc * row)
    r_1x1 = max(1, min(mu_loc, int(tile // max(row, 1.0))))
    scr_1x1 = _chi0_scratch_for(r_1x1, nu)
    acc0 = u["QM"]
    consumer = acc0 + window + scr_1x1
    residents = u["F"] if v_on_host else (u["QM"] + u["F"])
    banks = (px + py) * u["F1"]
    room = max(0.0, lim - residents)
    headroom_target = max(0.0, 0.84 * lim - residents)
    gate_1x1 = min(0.90 * room, headroom_target)
    if banks + consumer <= gate_1x1:
        return dict(layout="axis", residents=residents, xla=banks + consumer,
                    banks=banks, acc0=acc0, window=window, scratch=scr_1x1,
                    source=f"axis banks (px+py) F1 + chi0 [nq, mu, mu] + one {window / GB:.2f} GB "
                           "row window")
    is_cpu = (plat_u == "CPU")
    if not is_cpu:
        # Wave 27C/27D: 2D (mu_b, nu_c) sub-tile "axis" shrinks psi banks by (1/N_mu, 1/N_nu);
        # when v_on_host=True, acc0 also streams directly into QHostSpill (shrinking acc0 by
        # 1/(N_mu*N_nu)), whereas resident screening keeps acc0 resident on GPU.
        _last_terms: dict[tuple[int, int], tuple[float, float, float, float]] = {}

        def _need_chi_sub(s_mu: int, s_nu: int) -> float:
            psi_sub = C16 * d.n_parent * d.ns * nb * (s_mu + s_nu)
            acc_sub = C16 * d.nq * s_mu * s_nu if v_on_host else acc0
            row_sub = C16 * (2 * d.n_parent * d.ns * d.ns * s_nu + 2 * d.nk * s_nu + d.n_parent * d.ns * nb)
            win_sub = min(tile, s_mu * row_sub)
            r_sub = max(1, min(s_mu, int(tile // max(row_sub, 1.0))))
            scr_sub = _chi0_scratch_for(r_sub, s_nu)
            _last_terms[(s_mu, s_nu)] = (psi_sub, acc_sub, win_sub, scr_sub)
            return psi_sub + acc_sub + win_sub + scr_sub

        sel = select_subtile_2d_grid(
            mu_loc, nu, need_bytes_fn=_need_chi_sub, room_bytes=room, safety=0.90,
            headroom_target_bytes=headroom_target, max_slabs=32, ns=d.ns,
        )
        if sel is not None:
            n_mu, n_nu, s_mu, s_nu = sel
            psi_sub, acc_sub, win_sub, scr_sub = _last_terms[(s_mu, s_nu)]
            spill_tag = ", host-spill" if v_on_host else ", resident acc0"
            return dict(
                layout="axis", subtile_2d=(n_mu, n_nu),
                residents=residents, xla=psi_sub + acc_sub + win_sub + scr_sub,
                banks=psi_sub, acc0=acc_sub, window=win_sub, scratch=scr_sub,
                source=(f"axis {n_mu}x{n_nu} sub-tiles (S={s_mu}x{s_nu}{spill_tag}) "
                        f"+ one {win_sub / GB:.2f} GB row window"),
            )
    if residents + banks + consumer <= lim:
        return dict(layout="axis", residents=residents, xla=banks + consumer,
                    banks=banks, acc0=acc0, window=window, scratch=scr_1x1,
                    source=f"axis banks (px+py) F1 + chi0 [nq, mu, mu] + one {window / GB:.2f} GB "
                           "row window")
    return dict(layout="face", residents=residents, xla=consumer,
                banks=0.0, acc0=acc0, window=window, scratch=scr_1x1,
                source=f"face (borrowed canonical faces) + chi0 [nq, mu, mu] + one {window / GB:.2f} GB "
                       "row window")


def _p(stage, operands, xla, src_ops, src_xla, ranks):
    return memory.Price(operands=memory.Term(float(operands), source=src_ops),
                        xla=memory.Term(float(xla), source=src_xla), ranks=int(ranks), label=stage)


def vq_1q_route(d: Deck, P: int, *, budget: float | None = None,
                platform: str = "CUDA",
                mesh_shape: tuple[int, int] | None = None,
                return_host_spill: bool | None = None,
                host_budget: float | None = None,
                ctx1_pending: float | None = None,
                z_plan_override=None) -> tuple[float, bool]:
    """Post-W22/W24/W27D 1-q scanned ``V(q)`` face-finalize ``(peak_bytes, uses_1q_host)``.

    Resident: ``2*QM + F + M + 16*(Q+6)*mu*g_tile/P``.
    Wave 24B/24H/27D automatic 1-q ``QHostSpill`` (accelerators only, when ``B`` is
    already ``b_host_staged`` or resident > budget and ``Q > 1``): contracts 1-q
    at a time into ``V_host`` (``F + 2*M + 16*(3/P + 4/px)*mu*g_tile`` during
    loop including ``_b_bh``'s ``1/sqrt(P)`` all-gather intermediates).  When
    ``return_host_spill=True`` (Wave 27D one-shot GN/HL-PPM, COHSEX, X-only),
    ``V_q`` stays in ``QHostSpill`` and is never restored to GPU (no ``QM + F``
    floor).
    """
    from common.collectives import tier_pin_policy
    from gw.gflat_memory_model import should_promote_host_to_host_passes

    u = _units(d, P, mesh_shape=mesh_shape)
    plat_u = str(platform or "CUDA").strip().upper()
    is_cpu = plat_u == "CPU"
    is_cuda = plat_u == "CUDA"
    tier_pin = tier_pin_policy()
    fft_ok = bool(d.fft and len(d.fft) == 3 and all(int(x) > 1 for x in d.fft))
    if fft_ok:
        if z_plan_override is not None:
            z = z_plan_override
        else:
            z = zeta_plan(
                d, P, budget=budget, platform=platform,
                host_budget=host_budget, mesh_shape=mesh_shape,
            )
            lim_z = (
                default_budget_for_platform(platform, "local", ranks=P)
                if budget is None else float(budget)
            )
            if ctx1_pending is None:
                ctx1_eff = (
                    0.0 if (P <= 1 or plat_u in ("ROCM", "CPU"))
                    else _platform_contexts(plat_u, ranks=P)[0]
                )
            else:
                ctx1_eff = float(ctx1_pending)
            if should_promote_host_to_host_passes(
                z,
                n_q_selected=d.nq,
                is_cpu=is_cpu,
                is_cuda=is_cuda,
                psi_face_bytes=u["F"],
                m_bytes=u["M"],
                budget_bytes=lim_z,
                tier_pin=tier_pin,
                ctx1_pending=ctx1_eff,
            ):
                z = zeta_plan(
                    d, P, budget=budget, platform=platform,
                    host_budget=host_budget, mesh_shape=mesh_shape,
                    force_source="host_passes",
                )
        g_tile = int(z.g_tile)
    else:
        z = None
        ng_z = int(d.ng_zeta) if (d.ng_zeta is not None and int(d.ng_zeta) > 0) else int(d.ng)
        g_tile = max(1, min(ng_z, int((1 << 30) // max(1, 16 * 6 * u["mu"] // P))))
    resident = float(
        2.0 * u["QM"] + u["F"] + u["M"]
        + C16 * (d.nq + 6.0) * u["mu"] * g_tile / P
    )
    b_staged = bool(z is not None and getattr(z, "b_host_staged", False))
    if tier_pin == "gpu":
        b_staged = False
    if (not is_cpu) and d.nq > 1 and (b_staged or (budget is not None and resident > float(budget))):
        px = max(1, _mesh_shape(P, mesh_shape)[0])
        tile_1q = C16 * (3.0 / P + 4.0 / px) * u["mu"] * g_tile
        loop_peak = float(u["F"] + 2.0 * u["M"] + tile_1q)
        _cm = str(d.compute_mode or "").strip().lower()
        _diag = str(getattr(d, "screening_diagrams", "w_rpa") or "w_rpa").strip().lower()
        stays_on_host = (
            bool(return_host_spill) if return_host_spill is not None
            else (
                _cm in ("gn_ppm", "hl_ppm", "cohsex", "x_only")
                or (_cm in ("tangential", "full_tangential") and _diag == "w_rpa")
            )
        )
        if stays_on_host:
            return loop_peak, True
        return max(float(u["QM"] + u["F"]), loop_peak), True
    return resident, False


def _sigma_new(d: Deck, P: int, *, static: bool, sum_layout: str = "face",
               platform: str = "CUDA",
               mesh_shape: tuple[int, int] | None = None) -> float:
    """The Σ node's new bytes (``ppm_tau_kernel.sigma_pass_bytes``), every local row a cut."""
    from gw.ppm_tau_kernel import sigma_pass_bytes, sigma_row_plan
    from ffi.fft import kdft_kbox_refusal, kdft_refusal, klead_unfold_scratch_bytes
    px, py = _mesh_shape(P, mesh_shape)
    u = _units(d, P, mesh_shape=mesh_shape)
    plat_u = str(platform or "CUDA").strip().upper()
    fused_w = plat_u == "CUDA"
    # Match runtime mpa/sigma.py:3094-3108: ROCm k-box stores rows in kernel when
    # kdft_kbox_refusal is empty (64 KiB LDS single arm); beyond kdft's verified
    # range, ROCm falls back to hipFFT whose plan workspace prices one FFT batch.
    rocm_kbox_ok = (plat_u == "ROCM") and (kdft_kbox_refusal(d.kgrid, d.ns) == "")
    stores_rows_in_kernel = fused_w or rocm_kbox_ok
    rocm_hipfft_fallback = (
        (plat_u == "ROCM")
        and (not rocm_kbox_ok)
        and (kdft_refusal(d.kgrid) != "")
    )
    # Wave 23 Sigma_x slices sum bands to occupied states (bounded by nb_qp).
    face_div = math.lcm(px, py)
    nb_qp_pad = _pad(max(1, d.nb_qp), face_div)
    nb_eff = min(u["nb_face"], nb_qp_pad) if static else u["nb_face"]
    sizes = dict(nk=d.nk, n_parent=d.n_parent, n_w=d.nq, nb=nb_eff, nb_sig=nb_qp_pad,
                 n_rmu=u["mu"], ns=d.ns, px=px, py=py,
                 partner=int(d.trs and not static), static=static)
    # Orbit cuts are a property of the centroid table; here every ``g``-th local row, at most
    # 256 cuts a rank (the window search is quadratic in the cut count).
    L = u["mu"] // px
    g = max(1, -(-L // 256))
    R, windows = sigma_row_plan(**sizes, cuts=lambda: range(g, L, g), fused_w=fused_w)
    if fused_w:
        scratch_fn = lambda rows: klead_unfold_scratch_bytes(
            d.kgrid, d.ns, rows * (u["mu"] // py), optin=OPTIN_SMEM, fused_w=True)
    elif rocm_hipfft_fallback:
        scratch_fn = lambda rows: klead_unfold_scratch_bytes(
            d.kgrid, d.ns, rows * (u["mu"] // py), optin=0, fused_w=False)
    else:
        scratch_fn = lambda _rows: 0
    price = sigma_pass_bytes(
        **sizes, R=R, passes=len(windows), sum_layout=sum_layout,
        stores_rows_in_kernel=stores_rows_in_kernel, fused_w=fused_w,
        conj_on_load=(plat_u in ("CUDA", "ROCM")),
        scratch=scratch_fn)
    return price["new"]


def sigma_subtile_2d_route(
    d: Deck,
    P: int,
    *,
    base_no_poles: float,
    pole_store: float,
    budget: float,
    platform: str = "CUDA",
    mesh_shape: tuple[int, int] | None = None,
    static: bool = False,
    nb_override: int | None = None,
    row_w_extra_col: float = 0.0,
    row_w_extra_const: float = 0.0,
) -> dict | None:
    """Analytical 2D ``(N_mu, N_nu)`` sub-tile ``"axis"`` Sigma route mirroring ``choose_sigma_pole_slabs``."""
    from gw.ppm_tau_kernel import _sigma_row_bytes, sigma_pass_bytes, sigma_row_plan
    from gw.subtile_stream import plan_windows, select_subtile_2d_grid
    from ffi.fft import kdft_kbox_refusal, kdft_refusal, klead_unfold_scratch_bytes

    plat_u = str(platform or "CUDA").strip().upper()
    if plat_u == "CPU":
        return None
    room_before_poles = float(budget) - float(base_no_poles)
    if room_before_poles <= 0.0:
        return None
    px, py = _mesh_shape(P, mesh_shape)
    u = _units(d, P, mesh_shape=mesh_shape)
    mu_loc = max(1, u["mu"] // px)
    nu_loc = max(1, u["mu"] // py)
    fused_w = plat_u == "CUDA"
    rocm_kbox_ok = (plat_u == "ROCM") and (kdft_kbox_refusal(d.kgrid, d.ns) == "")
    stores_rows_in_kernel = fused_w or rocm_kbox_ok
    rocm_hipfft_fallback = (
        (plat_u == "ROCM")
        and (not rocm_kbox_ok)
        and (kdft_refusal(d.kgrid) != "")
    )
    face_div = math.lcm(px, py)
    nb_qp_pad = _pad(max(1, d.nb_qp), face_div)
    if nb_override is not None:
        nb_eff = int(nb_override)
    elif static:
        nb_eff = min(u["nb_face"], nb_qp_pad)
    else:
        nb_eff = u["nb_face"]
    sizes = dict(
        nk=d.nk, n_parent=d.n_parent, n_w=d.nq, nb=nb_eff, nb_sig=nb_qp_pad,
        n_rmu=u["mu"], ns=d.ns, px=px, py=py, partner=int(d.trs and not static), static=bool(static),
    )
    g = max(1, -(-mu_loc // 256))
    cuts_fn = lambda: range(g, mu_loc, g)
    has_w_extra = (float(row_w_extra_col) > 0.0 or float(row_w_extra_const) > 0.0)

    def _w_extra_for(nu_val: int) -> int:
        if not has_w_extra:
            return 0
        return int(math.ceil(
            float(row_w_extra_col) * float(nu_val) + float(row_w_extra_const)
        ))

    def _scratch_for(nu_val: int):
        if fused_w:
            return lambda rows: klead_unfold_scratch_bytes(
                d.kgrid, d.ns, int(rows) * int(nu_val), optin=OPTIN_SMEM, fused_w=True)
        if rocm_hipfft_fallback:
            return lambda rows: klead_unfold_scratch_bytes(
                d.kgrid, d.ns, int(rows) * int(nu_val), optin=0, fused_w=False)
        return lambda _rows: 0

    row_plan_cache: dict[int, tuple[int, int]] = {}
    est_cache: dict[tuple[int, int], tuple[int, float, float]] = {}

    def _need_sig_sub(s_mu: int, s_nu: int) -> float:
        rp = row_plan_cache.get(s_nu)
        w_extra = _w_extra_for(s_nu)
        if rp is None:
            if has_w_extra:
                row_b = _sigma_row_bytes(
                    nk=d.nk, n_parent=d.n_parent, n_w=d.nq, nb=nb_eff, nb_sig=nb_qp_pad,
                    ns=d.ns, nu=int(s_nu), partner=int(d.trs and not static), static=bool(static),
                    fused_w=fused_w,
                ) + w_extra
                r_e, w_e = plan_windows(mu_loc, row_b, cuts_fn)
            else:
                r_e, w_e = sigma_row_plan(**sizes, cuts=cuts_fn, fused_w=fused_w, nu_override=s_nu)
            rp = row_plan_cache[s_nu] = (int(r_e), len(w_e))
        r_est, p_est = rp
        r_est = min(int(r_est), int(s_mu))
        p_est = min(int(p_est), max(1, -(-int(s_mu) // max(1, r_est))))
        pass_est = sigma_pass_bytes(
            **sizes, R=r_est, passes=p_est, sum_layout="axis",
            stores_rows_in_kernel=stores_rows_in_kernel, fused_w=fused_w,
            conj_on_load=(plat_u in ("CUDA", "ROCM")),
            local_rows_override=s_mu, nu_override=s_nu,
            scratch=_scratch_for(s_nu),
        )
        poles_sub = float(pole_store) * (float(s_mu) / float(mu_loc)) * (float(s_nu) / float(nu_loc))
        pass_new = float(pass_est["new"]) + float(r_est) * float(w_extra)
        est_cache[(s_mu, s_nu)] = (r_est, poles_sub, pass_new)
        return poles_sub + pass_new

    sel = select_subtile_2d_grid(
        mu_loc, nu_loc, need_bytes_fn=_need_sig_sub,
        room_bytes=room_before_poles, safety=0.90, max_slabs=32,
        headroom_target_bytes=max(0.0, 0.84 * float(budget) - float(base_no_poles)),
        ns=d.ns,
        n_tau_eff=(1 if static else None),
    )
    if sel is None:
        return None
    n_mu, n_nu, s_mu, s_nu = sel
    r_est, poles_sub, pass_new = est_cache[(s_mu, s_nu)]
    return dict(
        subtile_2d=(n_mu, n_nu),
        s_mu=s_mu,
        s_nu=s_nu,
        R=r_est,
        poles_sub=poles_sub,
        pass_new=pass_new,
    )


@lru_cache(maxsize=4096)
def zeta_plan(d: Deck, P: int, *, budget: float | None = None,
              platform: str = "CUDA", host_budget: float | None = None,
              mesh_shape: tuple[int, int] | None = None,
              force_source: str | None = None):
    """The charge μ-batch fit's :class:`gw.gflat_memory_model.MuBatchPlan`, C on the face."""
    from types import SimpleNamespace
    from gw.gflat_memory_model import plan_zeta_route_g
    u = _units(d, P, mesh_shape=mesh_shape)
    lim = default_budget_for_platform(platform, "local", ranks=P) if budget is None else float(budget)
    plat_u = str(platform or "CUDA").strip().upper()
    is_cpu = plat_u == "CPU"
    meta = SimpleNamespace(nk_tot=d.nk, nspinor=d.ns, n_rmu_padded=u["mu"], n_rmu=u["mu"],
                           fft_grid=tuple(d.fft))
    r = (3.0 * d.ng / (4.0 * math.pi)) ** (1.0 / 3.0)
    n_a = max(d.fft)
    n_col = min(math.prod(d.fft) // n_a, math.ceil(1.2 * math.pi * r * r))
    hb = None if is_cpu else (
        host_share_for_platform(platform) if host_budget is None else float(host_budget)
    )
    if mesh_shape is not None:
        px, py = _mesh_shape(P, mesh_shape)
        mesh_arg = SimpleNamespace(shape={"x": px, "y": py}, size=int(P))
    else:
        mesh_arg = int(P)
    ng_z = int(d.ng_zeta) if (d.ng_zeta is not None and int(d.ng_zeta) > 0) else int(d.ng)
    fit_nb_left = int(d.nb_zeta_left) if (d.nb_zeta_left is not None and int(d.nb_zeta_left) > 0) else int(d.nb_qp)
    with _quiet():
        z = plan_zeta_route_g(meta=meta, mesh_xy=mesh_arg, n_q_selected=d.nq, ngkmax=ng_z,
                              psi_ngkmax=d.ng, fit_nb=u["nb_g"], fit_nb_left=fit_nb_left,
                              n_col=n_col, n_s=min(n_a, math.ceil(2.4 * r) + 1),
                              budget_gb=lim / GB, psi_face_bytes=u["F"],
                              n_parent=d.n_parent, factor_on_face=True,
                              host_budget_bytes=hb,
                              backend=("cpu" if is_cpu else plat_u.lower()),
                              force_source=force_source)
    return z


class _quiet:
    """The planners' banners and warnings off without disturbing a live run's memory state."""

    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore")
        self._sink = memory._HOOK.get("sink")
        self._saved = (
            dict(memory._PENDING),
            dict(memory._ROUTES),
            dict(memory._PLANNED),
            dict(memory._DOOMED),
            dict(memory._WARNED),
            list(memory._FINDINGS),
        )
        memory.set_sink(lambda *a, **k: None)

    def __exit__(self, *exc):
        memory.set_sink(self._sink)
        for table, prev in zip(
            (memory._PENDING, memory._ROUTES, memory._PLANNED,
             memory._DOOMED, memory._WARNED),
            self._saved[:5],
        ):
            table.clear()
            table.update(prev)
        memory._FINDINGS[:] = self._saved[5]
        self._w.__exit__(*exc)


def _tangential_route(d: Deck, P: int, *, budget: float,
                      mesh_shape: tuple[int, int] | None = None) -> dict:
    """The tangential Sigma call's factor layout and synthesis panel (mpa.sigma's own route)."""
    from types import SimpleNamespace
    from file_io.tangential_store import face_width
    from gw.mpa.sigma import (_tangential_panel_cost, _tangential_resident_bytes,
                              tangential_panel_route, tangential_row_window)
    from runtime.padding import combined_divisor
    px, py = _mesh_shape(P, mesh_shape)
    mu = _units(d, P, mesh_shape=mesh_shape)["mu"]
    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=mu))
    # Live Job 63147766 calibration: for compute_mode=tangential/full_tangential,
    # d.n_pole is mpa_n_poles (head/MPA pole count, e.g. 8), whereas the shared-pole
    # body model retains Kmax ~ 0.5..1.0 * N_mu poles (5,640 = 0.50*N_mu on MoS2 4x4
    # relaxed -> 2.54 GB/rank on axis, matching live tau.setup 2.91 GB to <3%).
    # Preserve historical Kmax=d.n_pole for legacy non-tangential calibration callers.
    if d.compute_mode in ("tangential", "full_tangential"):
        k_body = max(int(d.n_pole), int(-(-mu // 2)))
    else:
        k_body = int(d.n_pole)
    header = {"n_q_irr": d.nq, "Kmax": k_body}
    mesh = SimpleNamespace(shape={"x": px, "y": py}, size=P, axis_names=("x", "y"))
    unit = C16 * d.nk * (d.ns * mu) ** 2 / P               # tangential_recipe's U
    route = d.tangential_route
    L = mu // px
    g = max(1, -(-L // 256))
    row_win = tangential_row_window(meta, header, mesh_xy=mesh, budget=budget,
                                    cuts=lambda: range(g, L, g))
    layout, best = tangential_panel_route(meta, header, mesh_xy=mesh,
                                          layout="face" if route == "auto" else route,
                                          budget=budget, unit=unit, prefer_axis=route == "auto",
                                          row_window=row_win)
    b, c = (1, combined_divisor(px, py)) if best is None else best[2:]
    width = face_width(mesh, k_body, (0, c) if c < k_body else None)
    return dict(layout=layout, b=b, c=c, width=int(width), row_window=row_win,
                resident=_tangential_resident_bytes(meta, header, mesh_xy=mesh, layout=layout),
                workspace=_tangential_panel_cost(meta, header, b, c, mesh_xy=mesh,
                                                 layout=layout,
                                                 row_window=row_win)["workspace_bytes_per_rank"])


@lru_cache(maxsize=4096)
def _stage_model(d: Deck, P: int, eff_budget: float, platform: str,
                 tile: float, mesh_shape: tuple[int, int],
                 layout: str, restart: bool):
    """Single-pass cached GW stage model delegated to ``common.memory_plan._evaluate_gw_stage_model``."""
    from common.memory_plan import _evaluate_gw_stage_model

    return _evaluate_gw_stage_model(
        deck=d,
        mesh_shape=mesh_shape,
        budget_bytes=eff_budget,
        linalg=layout,
        backend=platform,
        tile_bytes=tile,
        include_hartree=True,
        self_consistent=False,
        restart=restart,
        build_inventory=True,
    )


def _get_stage_model(d: Deck, P: int, *, budget: float | None = None,
                     platform: str = "CUDA", tile_bytes: int | None = None,
                     mesh_shape: tuple[int, int] | None = None,
                     linalg: str = "auto", restart: bool = False):
    """Normalize arguments into one canonical cache key for :func:`_stage_model`."""
    from runtime.tiles import TILE_BYTES

    ranks = int(P)
    px, py = _mesh_shape(ranks, mesh_shape)
    layout = str(linalg or "auto").strip().lower()
    plat = str(platform or "CUDA").strip().upper()
    if budget is None:
        eff_budget = default_budget_for_platform(plat, layout, ranks=ranks)
    else:
        eff_budget = float(budget)
    tile = float(TILE_BYTES) if tile_bytes is None else float(tile_bytes)
    return _stage_model(d, ranks, eff_budget, plat, tile, (px, py), layout, bool(restart))


def stage_prices(d: Deck, P: int, *, budget: float | None = None,
                 platform: str = "CUDA", tile_bytes: int | None = None,
                 mesh_shape: tuple[int, int] | None = None,
                 linalg: str = "auto", restart: bool = False) -> dict:
    """``{stage: ((route, Price), ...)}`` per rank at ``P`` ranks; cheapest route first where
    a stage has two.  Stage names are the report's TIMING rows."""
    return dict(_stage_prices(d, int(P), budget=budget, platform=str(platform),
                              tile_bytes=tile_bytes, mesh_shape=mesh_shape,
                              linalg=str(linalg), restart=bool(restart)))


def _stage_prices(d: Deck, P: int, *, budget: float | None = None,
                  platform: str = "CUDA", tile_bytes: int | None = None,
                  mesh_shape: tuple[int, int] | None = None,
                  linalg: str = "auto", restart: bool = False) -> tuple:
    return _get_stage_model(
        d, int(P), budget=budget, platform=str(platform),
        tile_bytes=tile_bytes, mesh_shape=mesh_shape,
        linalg=str(linalg), restart=bool(restart),
    ).inventory


def stage_bytes(d: Deck, P: int, *, budget: float | None = None,
                platform: str = "CUDA", linalg: str = "auto") -> dict:
    """``{stage: (route, bytes per rank, budget)}``: each stage's cheapest route that fits its
    budget, else its cheapest route."""
    out = {}
    for name, routes in _stage_prices(d, int(P), budget=budget, platform=str(platform),
                                      linalg=str(linalg)):
        rows = [(r, p.bytes(),
                 (float(budget) if budget is not None
                  else default_budget_for_platform(
                      platform, "distributed" if r == "distributed" else "local",
                      ranks=int(P))))
                for r, p in routes]
        fit = [r for r in rows if r[1] <= r[2]]
        out[name] = (fit or sorted(rows, key=lambda r: r[1] - r[2]))[0]
    return out


def host_bytes(d: Deck, P: int, *, budget: float | None = None,
               platform: str = "CUDA",
               mesh_shape: tuple[int, int] | None = None,
               linalg: str = "auto", restart: bool = False) -> float:
    """Host bytes per rank: peak over ISDF / screening / Sigma host staging, plus ``HOST_BASE``."""
    return _get_stage_model(
        d, int(P), budget=budget, platform=str(platform),
        mesh_shape=mesh_shape, linalg=str(linalg), restart=bool(restart),
    ).host_bytes


def minimum_p(d: Deck, *, max_side: int = 64) -> dict:
    """The smallest square P whose every stage fits its budget, and the binding stage there
    (the Z store moves to disk past the host share, so the host is reported, not a wall)."""
    for side in range(1, max_side + 1):
        P = side * side
        rows = stage_bytes(d, P)
        if all(b <= lim for _, b, lim in rows.values()):
            name = max(rows, key=lambda k: rows[k][1] / rows[k][2])
            return dict(p=P, binding=name, route=rows[name][0], gb=rows[name][1] / GB, rows=rows,
                        host_gb=host_bytes(d, P) / GB)
    return dict(p=None, binding=None, route=None, gb=None, rows=None, host_gb=None)
