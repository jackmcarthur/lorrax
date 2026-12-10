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
#: lxkit.legs CUDA distributed context (cuSOLVERMp/NCCL), outside the pool.
CONTEXT = 3.6 * GB
#: lxkit.legs CUDA second_context: 0.0 (all cuSOLVERMp callers share one row-major grid).
SECOND_CONTEXT = 0.0
#: A100 opt-in shared memory per block: the mathdx mode-7 single arm (no run-time scratch).
OPTIN_SMEM = 166912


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


def _pad(n: int, p: int) -> int:
    return -(-int(n) // int(p)) * int(p)


def _mesh(P: int) -> tuple[int, int]:
    px = int(math.isqrt(int(P)))
    return px, int(P) // px


def _mesh_shape(P: int, mesh_shape: tuple[int, int] | None = None) -> tuple[int, int]:
    if mesh_shape is not None:
        return max(1, int(mesh_shape[0])), max(1, int(mesh_shape[1]))
    return _mesh(P)


def _platform_contexts(platform: str = "CUDA") -> tuple[float, float]:
    """``(distributed_context, second_context)`` bytes per rank for ``platform``."""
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
    return ctx1, ctx2


def _units(d: Deck, P: int) -> dict:
    mu, nb = _pad(d.nmu, P), _pad(d.nb, P)
    M = C16 * mu * mu / P
    return dict(mu=mu, nb=nb, M=M, QM=d.nq * M, n2=C16 * mu * mu,
                F=2 * C16 * d.n_parent * nb * d.ns * mu / P,
                PsiG=C16 * d.n_parent * nb * d.ns * d.ng / P)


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
               v_on_host: bool = False) -> dict:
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
    from runtime.tiles import TILE_BYTES
    u = _units(d, P)
    px, py = _mesh_shape(P, mesh_shape)
    lim = BUDGET["local"] if budget is None else float(budget)
    tile = float(TILE_BYTES) if tile_bytes is None else float(tile_bytes)
    mu, nb = u["mu"], u["nb"]
    nu = mu // py
    # w_isdf._get_chi_minimax_kernel_fused row_bytes: two parent Greens (GN-PPM's real τ), one
    # output's χ_R and its transform, and the window's ψ row.
    row = C16 * (2 * d.n_parent * d.ns * d.ns * nu + 2 * d.nk * nu + d.n_parent * d.ns * nb)
    window = min(tile, (mu // px) * row)
    acc0 = u["QM"]
    consumer = acc0 + window
    residents = u["F"] if v_on_host else (u["QM"] + u["F"])
    banks = (px + py) / 2 * u["F"]
    if residents + banks + consumer <= lim:
        return dict(layout="axis", residents=residents, xla=banks + consumer,
                    banks=banks, acc0=acc0, window=window,
                    source=f"axis banks (px+py)/2 F + chi0 [nq, mu, mu] + one {window / GB:.2f} GB "
                           "row window")
    return dict(layout="face", residents=residents, xla=consumer,
                banks=0.0, acc0=acc0, window=window,
                source=f"face (borrowed canonical faces) + chi0 [nq, mu, mu] + one {window / GB:.2f} GB "
                       "row window")


def sigma_sum_layout(d: Deck, P: int, *, budget: float | None = None,
                     mesh_shape: tuple[int, int] | None = None) -> dict:
    """Σ's sum-band operand layout (``subtile_stream.prepare_green_operands``): ``axis``
    (``(px + py)/2 · F`` = ``16·n_par·ns·nb·(mu/px + mu/py)``, O(sqrt(P))) where it fits
    ``budget``, else ``face`` (``0`` extra sum-band copy, O(1))."""
    u = _units(d, P)
    px, py = _mesh_shape(P, mesh_shape)
    lim = BUDGET["local"] if budget is None else float(budget)
    mode = str(d.compute_mode or "gn_ppm").strip().lower()
    is_tan = bool(d.n_pole) or mode in ("mpa", "tangential")
    is_ppm = mode in ("gn_ppm", "hl_ppm") and not is_tan
    if is_ppm:
        # Broken-TRS allocates B_branch = B +/- B_odd alongside Omega, B, B_odd (3.5*QM).
        sig_res = (1.5 if d.trs else 3.5) * u["QM"] + u["F"]
    elif mode == "x_only":
        sig_res = u["QM"] + u["F"]
    else:
        sig_res = 2.0 * u["QM"] + u["F"]
    psi_axis = C16 * d.n_parent * d.ns * u["nb"] * (u["mu"] // px + u["mu"] // py)
    axis_fits = (sig_res + psi_axis) <= lim
    layout = "axis" if axis_fits else "face"
    return dict(
        layout=layout,
        psi_bytes=psi_axis if axis_fits else 0.0,
        psi_axis=psi_axis,
        psi_face=0.0,
        residents=sig_res,
        scale="O(sqrt(P))" if (axis_fits and P > 1) else "O(1)",
    )


def _p(stage, operands, xla, src_ops, src_xla, ranks):
    return memory.Price(operands=memory.Term(float(operands), source=src_ops),
                        xla=memory.Term(float(xla), source=src_xla), ranks=int(ranks), label=stage)


def vq_1q_route(d: Deck, P: int, *, budget: float | None = None,
                platform: str = "CUDA",
                mesh_shape: tuple[int, int] | None = None) -> tuple[float, bool]:
    """Post-W22/W24 1-q scanned ``V(q)`` face-finalize ``(peak_bytes, uses_1q_host)``.

    Resident: ``2*QM + F + M + 16*(Q+6)*mu*g_tile/P``.
    Wave 24B/24H automatic 1-q ``QHostSpill`` (accelerators only, when ``B`` is
    already ``b_host_staged`` or resident > budget and ``Q > 1``): contracts 1-q
    at a time into ``V_host`` (``F + 2*M + 16*(3/P + 4/px)*mu*g_tile`` during
    loop including ``_b_bh``'s ``1/sqrt(P)`` all-gather intermediates, ``QM + F``
    after restore).
    """
    u = _units(d, P)
    fft_ok = bool(d.fft and len(d.fft) == 3 and all(int(x) > 1 for x in d.fft))
    if fft_ok:
        z = zeta_plan(d, P, budget=budget, platform=platform, mesh_shape=mesh_shape)
        g_tile = int(z.g_tile)
    else:
        z = None
        ng_z = int(d.ng_zeta) if (d.ng_zeta is not None and int(d.ng_zeta) > 0) else int(d.ng)
        g_tile = max(1, min(ng_z, int((1 << 30) // max(1, 16 * 6 * u["mu"] // P))))
    resident = float(
        2.0 * u["QM"] + u["F"] + u["M"]
        + C16 * (d.nq + 6.0) * u["mu"] * g_tile / P
    )
    is_cpu = str(platform or "CUDA").strip().upper() == "CPU"
    b_staged = bool(z is not None and getattr(z, "b_host_staged", False))
    if (not is_cpu) and d.nq > 1 and (b_staged or (budget is not None and resident > float(budget))):
        px = max(1, _mesh_shape(P, mesh_shape)[0])
        tile_1q = C16 * (3.0 / P + 4.0 / px) * u["mu"] * g_tile
        loop_peak = float(u["F"] + 2.0 * u["M"] + tile_1q)
        return max(float(u["QM"] + u["F"]), loop_peak), True
    return resident, False


def vq_1q_bytes(d: Deck, P: int, *, budget: float | None = None,
                platform: str = "CUDA",
                mesh_shape: tuple[int, int] | None = None) -> float:
    """Post-W22/W24 1-q scanned ``V(q)`` face-finalize peak bytes per rank."""
    return vq_1q_route(d, P, budget=budget, platform=platform, mesh_shape=mesh_shape)[0]


def _sigma_new(d: Deck, P: int, *, static: bool, sum_layout: str = "face",
               platform: str = "CUDA",
               mesh_shape: tuple[int, int] | None = None) -> float:
    """The Σ node's new bytes (``ppm_tau_kernel.sigma_pass_bytes``), every local row a cut."""
    from gw.ppm_tau_kernel import sigma_pass_bytes, sigma_row_plan
    from ffi.fft import klead_unfold_scratch_bytes
    px, py = _mesh_shape(P, mesh_shape)
    u = _units(d, P)
    fused_w = str(platform or "CUDA").strip().upper() == "CUDA"
    # Wave 23 Sigma_x slices sum bands to occupied states (bounded by nb_qp).
    nb_eff = min(u["nb"], _pad(max(1, d.nb_qp), P)) if static else u["nb"]
    sizes = dict(nk=d.nk, n_parent=d.n_parent, n_w=d.nq, nb=nb_eff, nb_sig=_pad(d.nb_qp, P),
                 n_rmu=u["mu"], ns=d.ns, px=px, py=py,
                 partner=int(d.trs and not static), static=static)
    # Orbit cuts are a property of the centroid table; here every ``g``-th local row, at most
    # 256 cuts a rank (the window search is quadratic in the cut count).
    L = u["mu"] // px
    g = max(1, -(-L // 256))
    R, windows = sigma_row_plan(**sizes, cuts=lambda: range(g, L, g), fused_w=fused_w)
    scratch_fn = (
        (lambda rows: klead_unfold_scratch_bytes(d.kgrid, d.ns, rows * (u["mu"] // py),
                                                 optin=OPTIN_SMEM, fused_w=True))
        if fused_w else (lambda _rows: 0)
    )
    price = sigma_pass_bytes(
        **sizes, R=R, passes=len(windows), sum_layout=sum_layout,
        stores_rows_in_kernel=fused_w, fused_w=fused_w,
        scratch=scratch_fn)
    return price["new"]


@lru_cache(maxsize=4096)
def zeta_plan(d: Deck, P: int, *, budget: float | None = None,
              platform: str = "CUDA", host_budget: float | None = None,
              mesh_shape: tuple[int, int] | None = None):
    """The charge μ-batch fit's :class:`gw.gflat_memory_model.MuBatchPlan`, C on the face."""
    from types import SimpleNamespace
    from gw.gflat_memory_model import plan_zeta_route_g
    u = _units(d, P)
    lim = BUDGET["local"] if budget is None else float(budget)
    plat_u = str(platform or "CUDA").strip().upper()
    is_cpu = plat_u == "CPU"
    meta = SimpleNamespace(nk_tot=d.nk, nspinor=d.ns, n_rmu_padded=u["mu"], n_rmu=u["mu"],
                           fft_grid=tuple(d.fft))
    r = (3.0 * d.ng / (4.0 * math.pi)) ** (1.0 / 3.0)
    n_a = max(d.fft)
    n_col = min(math.prod(d.fft) // n_a, math.ceil(1.2 * math.pi * r * r))
    hb = None if is_cpu else (HOST_SHARE if host_budget is None else float(host_budget))
    if mesh_shape is not None:
        px, py = _mesh_shape(P, mesh_shape)
        mesh_arg = SimpleNamespace(shape={"x": px, "y": py}, size=int(P))
    else:
        mesh_arg = int(P)
    ng_z = int(d.ng_zeta) if (d.ng_zeta is not None and int(d.ng_zeta) > 0) else int(d.ng)
    with _quiet():
        z = plan_zeta_route_g(meta=meta, mesh_xy=mesh_arg, n_q_selected=d.nq, ngkmax=ng_z,
                              psi_ngkmax=d.ng, fit_nb=u["nb"], fit_nb_left=d.nb_qp,
                              n_col=n_col, n_s=min(n_a, math.ceil(2.4 * r) + 1),
                              budget_gb=lim / GB, psi_face_bytes=u["F"],
                              n_parent=d.n_parent, factor_on_face=True,
                              host_budget_bytes=hb,
                              backend=("cpu" if is_cpu else plat_u.lower()))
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


def _tangential_route(d: Deck, P: int, *, budget: float) -> dict:
    """The tangential Sigma call's factor layout and synthesis panel (mpa.sigma's own route)."""
    from types import SimpleNamespace
    from gw.mpa.sigma import (_tangential_panel_cost, _tangential_resident_bytes,
                              tangential_panel_route, tangential_row_window)
    from runtime.padding import combined_divisor
    px, py = _mesh(P)
    mu = _pad(d.nmu, P)
    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=mu))
    header = {"n_q_irr": d.nq, "Kmax": d.n_pole}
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
    return dict(layout=layout, b=b, c=c, row_window=row_win,
                resident=_tangential_resident_bytes(meta, header, mesh_xy=mesh, layout=layout),
                workspace=_tangential_panel_cost(meta, header, b, c, mesh_xy=mesh,
                                                 layout=layout,
                                                 row_window=row_win)["workspace_bytes_per_rank"])


def stage_prices(d: Deck, P: int, *, budget: float | None = None,
                 platform: str = "CUDA", tile_bytes: int | None = None,
                 mesh_shape: tuple[int, int] | None = None) -> dict:
    """``{stage: ((route, Price), ...)}`` per rank at ``P`` ranks; cheapest route first where
    a stage has two.  Stage names are the report's TIMING rows."""
    return dict(_stage_prices(d, int(P), budget=budget, platform=str(platform),
                              tile_bytes=tile_bytes, mesh_shape=mesh_shape))


@lru_cache(maxsize=4096)
def _stage_prices(d: Deck, P: int, *, budget: float | None = None,
                  platform: str = "CUDA", tile_bytes: int | None = None,
                  mesh_shape: tuple[int, int] | None = None) -> tuple:
    from gw.screening import screening_host_staging_plan
    from gw.w_isdf import dyson_lu_workspace, dyson_q_chunk, dyson_room, dyson_route_prices
    from runtime.tiles import TILE_BYTES
    u = _units(d, P)
    px, py = _mesh_shape(P, mesh_shape)
    local_budget = BUDGET["local"] if budget is None else float(budget)
    dist_budget = BUDGET["distributed"] if budget is None else float(budget)
    tile = float(TILE_BYTES) if tile_bytes is None else float(tile_bytes)
    ctx1, ctx2 = _platform_contexts(platform)
    is_cpu = str(platform or "CUDA").strip().upper() == "CPU"
    M, QM, F, PsiG, n2, mu = u["M"], u["QM"], u["F"], u["PsiG"], u["n2"], u["mu"]
    st = {}
    trace = "Wave 24 calibrated inventory"
    z = zeta_plan(d, P, budget=local_budget, platform=platform, mesh_shape=mesh_shape)
    psi_dev = (
        PsiG if z.source == "resident"
        else (float(z.breakdown.get("conj ψ(G) slice (device_passes)", 0.0))
              if z.source == "device_passes" else 0.0)
    )
    # ISDF setup + I/O: load_parent_psi_G chunks band reads via route_g_load_band_chunk
    # (<= TILE_BYTES), and Route-G Tiers 2/3 place psi(G) on host (psi_dev == 0).
    load_tmp = min(3.0 * PsiG, 2.0 * tile)
    load = _p("ISDF load", psi_dev + F, load_tmp,
              "psi(G) device slice + faces" if psi_dev > 0 else "faces (psi(G) on host)",
              f"chunked band read + face exchange <= 2*TILE [{trace}]", P)
    st["ISDF load"] = (("only", load),)
    # gw_init's canonical Coulomb all-q validation: Wave 22 width-1 lax.scan (~3 M temp).
    w = validation_width(d, P, budget=local_budget)
    check = _p("Coulomb all-q validation", QM + F, VALIDATION_PER_Q * w * M, "V(q) + faces",
               f"{VALIDATION_PER_Q} M per q, width-{w} scan [{trace}]", P)
    st["Coulomb all-q validation"] = (("only", check),)
    st["ISDF setup + I/O"] = (("only", max(load, check, key=lambda p: p.bytes())),)
    # zeta_fit.CCT: bounded column-tile working set <= max(4*TILE_BYTES, 2*M) beside C_q (QM).
    # On accelerators, parent_psi.psi_G spills once across CCT + factor B when
    # psi_dev + F + 3.5*QM > 0.75 * budget (matching runtime gw_init / isdf_fitting.py).
    cct_ws = min((d.nk + d.n_parent) * (d.ns ** 2) * M + F, max(4.0 * tile, 2.0 * M))
    psi_cct_spill = (not is_cpu) and (psi_dev > 0.0) and ((psi_dev + F + 3.5 * QM) > 0.75 * local_budget)
    cct_psi = 0.0 if psi_cct_spill else psi_dev
    st["zeta C = (psi psi)(psi psi)^H"] = (("only", _p(
        "zeta CCT", cct_psi + F, QM + cct_ws,
        "faces (psi(G) on host)" if cct_psi == 0.0 else "psi(G) slice + faces",
        f"C_q + bounded column-tile ws <= max(4*TILE_BYTES, 2*M) [{trace}]", P)),)
    # zeta_fit.cholesky (charge B, rank-truncated pseudo-inverse):
    # Distributed face 1-q in-place replacement; spills C_q to QHostSpill on GPU when > budget.
    whole_q = -(-d.nq // P)
    cpu_eigh_pool = (2.5 * M) if is_cpu else 0.0
    dist_eigh_extra = (5.0 * M if d.nq > 1 else 6.0 * M) + ctx1 + cpu_eigh_pool
    fac_budget = local_budget if budget is None else float(budget)
    fac_loc_spill = psi_cct_spill
    fac_dist_spill = (not is_cpu) and (psi_dev > 0.0) and ((psi_dev + F + 3.5 * QM) > 0.75 * fac_budget)
    fac_dist_1q_host = (not is_cpu) and (d.nq > 1) and ((F + QM + dist_eigh_extra) > fac_budget)
    st["zeta factor B"] = (
        ("local", _p("zeta factor", (0.0 if fac_loc_spill else psi_dev) + F + QM,
                     5.5 * whole_q * n2 + QM,
                     "faces + C" if fac_loc_spill else "psi(G) slice + faces + C",
                     f"5.5 whole mu^2 per q owner + B [{trace}]", P)),
        ("distributed", _p("zeta factor",
                           F if fac_dist_1q_host else ((0.0 if fac_dist_spill else psi_dev) + F + QM),
                           (dist_eigh_extra + M) if fac_dist_1q_host else dist_eigh_extra,
                           "faces (C/B 1-q host)" if fac_dist_1q_host else "faces + C/B",
                           ("1-q host-staged face eigh 6*M + contexts"
                            if fac_dist_1q_host else "1-q in-place face eigh (Q+5) M + contexts"),
                           P)))
    cpu_zstore = float(z.store_bytes) if (is_cpu and z.placement == "host") else 0.0
    b_note = ", B host" if getattr(z, "b_host_staged", False) else ""
    st["zeta mu-batch"] = (("only", _p("zeta mu-batch", F + cpu_zstore, max(0.0, z.min_config_bytes - F),
                                       "faces + CPU ZStore" if cpu_zstore > 0 else "faces",
                                       f"plan_zeta_route_g ({z.source}, {z.n_r_passes} pass{b_note}) smallest config",
                                       P)),)
    # V(q) on route G: unified with vq_1q_route() (resident or 1-q QHostSpill).
    vq_tot, vq_1q_host = vq_1q_route(d, P, budget=local_budget, platform=platform, mesh_shape=mesh_shape)
    vq_res = (QM + F) if vq_1q_host else (2.0 * QM + F)
    st["V(q)"] = (("only", _p("V(q)", min(vq_tot, vq_res), max(0.0, vq_tot - min(vq_tot, vq_res)),
                              "V(q) + faces (B 1-q host)" if vq_1q_host else "B + V accumulator + faces",
                              f"plan_zeta_route_g G tile (g_tile={z.g_tile}) [{trace}]", P)),)
    # W Dyson + automatic Wave 24C host-staged screening plan (single source of truth).
    contexts = ctx1 + ctx2
    # When budget is None, dist_budget = BUDGET["distributed"] already withholds ctx1;
    # evaluate pre-context headroom against local_budget to avoid double-counting ctx1.
    dyson_budget = local_budget if budget is None else float(budget)
    # Wave 23 cross-role spill keeps only V_q + chi0 + F live during Dyson (not 3*QM).
    alloc_room = max(0.0, dyson_budget - 2.0 * QM - F)
    q_chunk = dyson_q_chunk(mu, d.nq, P, dyson_budget, contexts=contexts,
                            allocator_room=alloc_room)

    def _query_lu_ws(tier: int):
        if P <= 1:
            return memory.Term(source="one rank: no mesh LU")
        qc_t = q_chunk if tier == 0 else 1
        ar_t = alloc_room if tier == 0 else max(0.0, dyson_budget - F)
        try:
            rm_t = dyson_room(mu, d.nq, P, dyson_budget, contexts, ar_t,
                              q_chunk=qc_t, host_staged_tier=tier)
            return dyson_lu_workspace(mu, px, py, platform=platform, room=rm_t)
        except ValueError:
            return None

    lu_ws = _query_lu_ws(0)
    lu_ws_t2 = _query_lu_ws(2)
    lu_ws_bytes = float(lu_ws.at(P)) if lu_ws is not None else 0.0
    lu_ws_t2_bytes = float(lu_ws_t2.at(P)) if lu_ws_t2 is not None else None
    mode = str(d.compute_mode or "gn_ppm").strip().lower()
    is_ppm = mode in ("gn_ppm", "hl_ppm") and not d.n_pole
    scr_plan = screening_host_staging_plan(
        n_mu=mu, n_q=d.nq, ranks=P, F_bytes=F, budget_bytes=dyson_budget,
        platform=platform, mode=mode, trs_allowed=bool(d.trs),
        persist_w0=bool(d.persist_w0), contexts_bytes=contexts,
        lu_ws_res_bytes=lu_ws_bytes, lu_ws_t2_bytes=lu_ws_t2_bytes,
        qc_res=q_chunk, host_budget_bytes=(None if is_cpu else HOST_SHARE),
    )
    host_staged = (scr_plan.mode == "host_staged")
    # chi.exec: sum-band layout beside F (if V_q host-staged) or V(q) + F.
    chi = chi0_route(d, P, budget=local_budget, tile_bytes=tile_bytes,
                     mesh_shape=(px, py), v_on_host=host_staged)
    st["chi0"] = (("only", _p("chi0", chi["residents"], chi["xla"],
                              "faces (V_q on host)" if host_staged else "V(q) + faces",
                              f"{chi['source']} [{trace}]", P)),)
    st["W slice to IBZ"] = (("only", _p("W slice to IBZ", F if host_staged else (QM + F), QM,
                                        "faces (V_q on host)" if host_staged else "V(q) + faces",
                                        f"IBZ-sliced chi0 (QM) [{trace}]", P)),)
    loc, dist = dyson_route_prices(mu, d.nq, P, memory.Term(
        contexts, source=f"lxkit.legs {platform} contexts"), lu_ws,
        q_chunk=q_chunk)
    beside = _p("W", F, 0.0, "faces", "", P)
    staged_lu_ok = lu_ws_t2 is not None
    if host_staged and staged_lu_ok:
        staged_w_tot = scr_plan.dyson_t2_bytes
        staged_w_res = F
        staged_ctx_term = memory.Term(contexts, source=f"lxkit.legs {platform} contexts")
        dist_price = memory.Price(
            operands=memory.Term(float(staged_w_res), source="faces (1-q host Dyson)"),
            xla=memory.Term(max(0.0, float(staged_w_tot) - float(staged_w_res) - float(contexts)),
                            source="Wave 24C host-staged 1-q Dyson T2 + LU"),
            outside=staged_ctx_term,
            ranks=int(P), label="W",
        )
        st["W"] = (("local", loc + beside), ("distributed", dist_price))
    else:
        st["W"] = (("local", loc + beside),) + (
            () if lu_ws is None else (("distributed", dist + beside),))
    if d.persist_w0:
        n_w_live = 2 if is_ppm else 1
        slab_cap = float(256 << 20)
        persist_stage = min(QM, max(M, slab_cap)) + min(QM, slab_cap)
        if host_staged:
            st["W persist"] = (("only", _p(
                "W persist", M + F, persist_stage,
                "1-q W0 slab + faces (QHostSpill)",
                "1-q streamed unpack + 256 MiB SlabIO staging", P)),)
        else:
            st["W persist"] = (("only", _p(
                "W persist", QM + n_w_live * QM + F, persist_stage,
                "V(q) + live W(q) + faces",
                "q-chunk unpack (<= max(M, 256 MiB)) + 256 MiB SlabIO staging", P)),)
    # Sigma exchange: Wave 23 spills idle W_by_role on GPU (and Wave 24C runs early Sigma_x),
    # and slices sum bands to occupied states; on CPU W_by_role remains in shared RAM.
    ex_res_cpu = QM + (QM if d.n_pole else (2 * QM if is_ppm else (QM if mode == "cohsex" else 0.0))) + F
    ex_res = ex_res_cpu if is_cpu else (QM + F)
    sig_ex_axis = _sigma_new(d, P, static=True, sum_layout="axis", platform=platform, mesh_shape=(px, py))
    sig_ex_face = _sigma_new(d, P, static=True, sum_layout="face", platform=platform, mesh_shape=(px, py))
    sig_ex_new = sig_ex_axis if (ex_res + sig_ex_axis <= local_budget) else sig_ex_face
    st["Sigma exchange"] = (("only", _p("Sigma exchange", ex_res, sig_ex_new,
                                        "V(q) + faces (W spilled)" if not is_cpu else "V(q) + live W + faces",
                                        f"ppm_tau_kernel.sigma_pass_bytes (static, occ slice) [{trace}]", P)),)
    # GN-PPM fit: Wave 23 in-place probe donation (or Wave 24C fused 1-q host-staged fit).
    if host_staged:
        fit_tot = max(0.75 * QM + F, 1.0 * QM + F + sig_ex_face)
        st["GN-PPM fit"] = (("only", _p(
            "GN-PPM fit", F, max(0.0, fit_tot - F),
            "faces (fused 1-q host-staged GN-PPM)",
            f"0.75*QM tail mask / 1-q invalid static COHSEX [{trace}]", P)),)
    else:
        fit_donated = max(3.0 * QM + F, (2.5625 if d.trs else 3.5625) * QM + F + 2.0 * M)
        st["GN-PPM fit"] = (("only", _p(
            "GN-PPM fit", 2.0 * QM + F, max(0.0, fit_donated - (2.0 * QM + F)),
            "Wc0 + Wci + faces (V_q released)",
            f"Wave 23 donated 1-q fit + bool mask [{trace}]", P)),)
    # Sigma tau sweep: chooses axis when tau_res + sig_axis_new fits budget, else face;
    # on accelerators, auto-slabs host pole_store into K slabs if face still exceeds budget.
    # Broken-TRS allocates B_branch = B +/- B_odd alongside Omega, B, B_odd (3.5*QM device).
    pole_store = ((1.5 if d.trs else 3.5) * QM) if is_ppm else 0.0
    tau_res = (pole_store + F) if is_ppm else ex_res_cpu
    sig_axis_new = _sigma_new(d, P, static=False, sum_layout="axis", platform=platform, mesh_shape=(px, py))
    sig_face_new = _sigma_new(d, P, static=False, sum_layout="face", platform=platform, mesh_shape=(px, py))
    if (tau_res + sig_axis_new) <= local_budget:
        sig_pass_new = sig_axis_new
        sig_tau_res = tau_res
        sig_tau_desc = f"axis sum-band + row pass [{trace}]"
    elif (not is_cpu) and is_ppm and pole_store > 0.0 and (tau_res + sig_face_new) > local_budget:
        avail = max(1.0, local_budget - F - sig_face_new)
        k_slabs = max(2, int(math.ceil(pole_store / avail)))
        sig_pass_new = sig_face_new
        sig_tau_res = F + pole_store / float(k_slabs)
        sig_tau_desc = f"face sum-band + {k_slabs}-slab host poles [{trace}]"
    else:
        sig_pass_new = sig_face_new
        sig_tau_res = tau_res
        sig_tau_desc = f"face sum-band (borrowed faces) + row pass [{trace}]"
    st["Sigma tau sweep"] = (("only", _p("Sigma tau sweep", sig_tau_res, sig_pass_new,
                                         "GN-PPM poles + faces (V_q & Wc0 freed)",
                                         sig_tau_desc, P)),)
    if d.n_pole:
        tan = _tangential_route(d, P, budget=local_budget - (QM + QM + F))
        row_win = tan["row_window"]
        w_pair = 2 * C16 * d.nq * row_win * (mu // py) if row_win is not None else 2 * QM
        sigma_new = sig_face_new
        floor = w_pair + sigma_new
        ws_total = (tan["workspace"] + w_pair) if row_win is not None else tan["workspace"]
        panel_desc = (f"1D row-window R={row_win}/{mu // px} synthesis panel b={tan['b']} c={tan['c']}"
                      if row_win is not None else f"synthesis panel b={tan['b']} c={tan['c']}")
        st["Sigma tau sweep (tangential)"] = (("only", _p(
            "Sigma tau sweep (tangential)", QM + QM + F + tan["resident"],
            max(ws_total, floor),
            f"V(q) + B + faces + pole factors ({tan['layout']} layout)",
            f"{panel_desc} (mpa.sigma._tangential_panel_cost), "
            f"at least the W pair + row pass [{trace}]", P)),)
    st["Sigma other"] = (("only", _p("Sigma other", sig_tau_res, sig_pass_new,
                                     "Sigma tau residents",
                                     f"{sig_tau_desc}", P)),)
    # Sigma Hartree: Wave 23 spills W_by_role across Hartree on GPU (Wave 24C holds only F).
    from gw.qsgw_density import DENSITY_BOX_COPIES, density_band_chunk
    from runtime.tiles import tile_units
    n_r = math.prod(d.fft)
    nb_h = _pad(d.nb_qp, P)
    nb_loc = nb_h // P
    sphere = C16 * d.n_parent * nb_h * d.ns * d.ng / P
    chunk = nb_loc if d.hartree_unchunked else density_band_chunk(
        n_loc=nb_loc, k_tile=1, ns=d.ns, n_grid=n_r)
    density = (2 if d.hartree_unchunked else DENSITY_BOX_COPIES) * C16 * chunk * d.ns * n_r
    per_band = 4 * C16 * d.ns * n_r
    sweep_chunk = -(-nb_loc // -(-nb_loc // tile_units(per_band, nb_loc)))
    sweep = (4 * C16 * nb_loc * d.ns * _pad(d.ng, P) + 2 * C16 * nb_h * nb_h
             + per_band * sweep_chunk)
    hartree_res = F if host_staged else ex_res
    st["Sigma Hartree"] = (("only", _p("Sigma Hartree", hartree_res + sphere, max(density, sweep),
                                       "Sigma residents + psi(G) wedge sphere",
                                       "max(density step boxes "
                                       + ("(all local bands)" if d.hartree_unchunked else "(band chunk)")
                                       + ", V_H sweep k step + boxes)", P)),)
    return tuple(st.items())


def stage_bytes(d: Deck, P: int, *, budget: float | None = None,
                platform: str = "CUDA") -> dict:
    """``{stage: (route, bytes per rank, budget)}``: each stage's cheapest route that fits its
    budget, else its cheapest route."""
    out = {}
    for name, routes in _stage_prices(d, int(P), budget=budget, platform=str(platform)):
        rows = [(r, p.bytes(),
                 (float(budget) if budget is not None
                  else BUDGET["distributed" if r == "distributed" else "local"]))
                for r, p in routes]
        fit = [r for r in rows if r[1] <= r[2]]
        out[name] = (fit or sorted(rows, key=lambda r: r[1] - r[2]))[0]
    return out


#: Host bytes per rank beside the Z store: MoS2/hBN N_mu 3264-16320 at P = 4 measured
#: 5.7-8.8 GB/rank above it (the process, the psi(G) read staging); the planner's host share
#: is 0.8 of a Perlmutter GPU node's 256 GB over its 4 ranks.
HOST_BASE, HOST_SHARE = 9e9, 0.8 * 256e9 / 4


def host_bytes(d: Deck, P: int, *, budget: float | None = None,
               platform: str = "CUDA",
               mesh_shape: tuple[int, int] | None = None) -> float:
    """Host bytes per rank: peak over ISDF / screening / Sigma host staging, plus ``HOST_BASE``."""
    z = zeta_plan(d, int(P), budget=budget, platform=platform, mesh_shape=mesh_shape)
    z_store_host = float(z.store_bytes) if z.placement == "host" else 0.0
    z_host = (
        z_store_host
        + float(getattr(z, "psi_host_bytes", 0.0))
        + float(getattr(z, "b_host_bytes", 0.0))
    )
    is_cpu = str(platform or "CUDA").strip().upper() == "CPU"
    if not is_cpu:
        from gw.screening import screening_host_staging_plan
        from gw.w_isdf import dyson_lu_workspace, dyson_q_chunk, dyson_room
        u = _units(d, int(P))
        px, py = _mesh_shape(int(P), mesh_shape)
        lim = BUDGET["local"] if budget is None else float(budget)
        psi_dev = (
            float(u["PsiG"]) if z.source == "resident"
            else (
                float(z.breakdown.get("conj ψ(G) slice (device_passes)", 0.0))
                if z.source == "device_passes"
                else 0.0
            )
        )
        ctx1, ctx2 = _platform_contexts(platform)
        # Align PsiG spill check with runtime gw_init.should_spill_parent_psi_during_cct (3.5 * QM).
        psi_cct_spill = (psi_dev > 0.0) and ((psi_dev + u["F"] + 3.5 * u["QM"]) > 0.75 * lim)
        dist_eigh_extra = (5.0 * u["M"] if d.nq > 1 else 6.0 * u["M"]) + ctx1
        fac_dist_1q_host = (d.nq > 1) and ((u["F"] + u["QM"] + dist_eigh_extra) > lim)
        b_will_host = bool(fac_dist_1q_host or getattr(z, "b_host_staged", False))
        if psi_cct_spill:
            z_host = max(z_host, psi_dev)
        if b_will_host:
            psi_during_fac = (
                float(getattr(z, "psi_host_bytes", 0.0))
                if z.source == "host"
                else (psi_dev if psi_cct_spill else 0.0)
            )
            t3_z_live = z_store_host if z.source == "host_passes" else 0.0
            z_host = max(z_host, psi_during_fac + float(u["QM"]) + t3_z_live)
        _, vq_1q_host = vq_1q_route(d, int(P), budget=lim, platform=platform, mesh_shape=mesh_shape)
        if vq_1q_host:
            z_host = max(z_host, z_store_host + float(u["QM"]))

        mode = str(d.compute_mode or "gn_ppm").strip().lower()
        if mode != "x_only":
            contexts = ctx1 + ctx2
            alloc_room = max(0.0, lim - 2.0 * u["QM"] - u["F"])
            qc = dyson_q_chunk(u["mu"], d.nq, int(P), lim, contexts=contexts,
                               allocator_room=alloc_room)

            def _lu_bytes(tier: int) -> float | None:
                if int(P) <= 1:
                    return 0.0
                qc_t = qc if tier == 0 else 1
                ar_t = alloc_room if tier == 0 else max(0.0, lim - u["F"])
                try:
                    rm_t = dyson_room(u["mu"], d.nq, int(P), lim, contexts, ar_t,
                                      q_chunk=qc_t, host_staged_tier=tier)
                    with _quiet():
                        return float(dyson_lu_workspace(
                            u["mu"], px, py, platform=platform, room=rm_t).at(int(P)))
                except (ValueError, RuntimeError):
                    return None

            lu_res_b = _lu_bytes(0)
            lu_t2_b = _lu_bytes(2)
            scr_plan = screening_host_staging_plan(
                n_mu=u["mu"], n_q=d.nq, ranks=int(P), F_bytes=u["F"],
                budget_bytes=lim, platform=platform, mode=mode,
                trs_allowed=bool(d.trs), persist_w0=bool(d.persist_w0),
                contexts_bytes=contexts,
                lu_ws_res_bytes=(0.0 if lu_res_b is None else lu_res_b),
                lu_ws_t2_bytes=lu_t2_b, qc_res=qc,
                host_budget_bytes=HOST_SHARE,
            )
            if scr_plan.mode == "host_staged":
                z_host = max(z_host, float(scr_plan.host_bytes))
            is_ppm = mode in ("gn_ppm", "hl_ppm") and not d.n_pole
            if is_ppm:
                pole_store = (1.5 if d.trs else 3.5) * u["QM"]
                pole_host = (1.5 if d.trs else 2.5) * u["QM"]
                sig_face_new = _sigma_new(
                    d, int(P), static=False, sum_layout="face",
                    platform=platform, mesh_shape=(px, py))
                if (pole_store + u["F"] + sig_face_new) > lim:
                    z_host = max(z_host, pole_host)
    return HOST_BASE + z_host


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
