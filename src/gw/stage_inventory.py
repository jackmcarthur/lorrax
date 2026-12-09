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
#: lxkit.legs CUDA second_context: cuSOLVERMp's other grid layout (LU's beside eigh's).
SECOND_CONTEXT = 1.98 * GB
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
    2: a slab (a second V(q) stack, the long-range channel).  ``validation_width``: q per
    program of the all-q Coulomb validation; ``"auto"``, the run's own choice (the widest of
    min(64, nk), /2, ... 1 that fits the budget, floor 1: :func:`validation_width`).
    ``n_pole``: the tangential store's pole columns per q (``Kmax``; 0: GN-PPM only).
    ``tangential_route``: ``"auto"``, the Σ schedule's own choice (replicated pole columns
    where they fit, else the face panels); ``"face"`` or ``"axis"`` holds it there.
    ``compute_mode``: GW self-energy ansatz (``"gn_ppm"``, ``"hl_ppm"``, ``"cohsex"``,
    ``"mpa"``, ``"tangential"``, ``"x_only"``).  ``persist_w0``: whether ``W0_qmunu`` is
    written to the ISDF tensor file.  ``write_zeta_file``: whether ``tmp/zeta_q.h5`` is
    written (post-W21 ``af81f6017`` can skip it while retaining the tensor file)."""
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


#: The all-q Coulomb validation's program per q (gw_init._canonical_coulomb_stats: the q and
#: -q unfolds, their masked difference and the finite-stats pass; Al2O3 4^3 P4 took 64 q in
#: 36.9 GB above its residents).
VALIDATION_PER_Q = 4


def validation_width(d: Deck, P: int, *, budget: float | None = None) -> int:
    """q per program of the all-q Coulomb validation: ``d.validation_width``, or under ``"auto"``
    the run's own rule (gw_init._canonical_coulomb_stats' memory.admit): the widest of
    min(64, nk), its halvings, ... 1 whose program fits the room beside V(q) and the faces,
    floor 1 (the rung that runs where nothing fits)."""
    if d.validation_width != "auto":
        return int(d.validation_width)
    u = _units(d, P)
    lim = BUDGET["local"] if budget is None else float(budget)
    room = lim - (u["QM"] + u["F"])
    width = min(64, int(d.nk))
    while width > 1 and VALIDATION_PER_Q * width * u["M"] > room:
        width //= 2
    return max(1, width)


def chi0_route(d: Deck, P: int, *, budget: float | None = None,
               tile_bytes: int | None = None,
               mesh_shape: tuple[int, int] | None = None) -> dict:
    """χ₀'s sum-band layout and its bytes (subtile_stream.prepare_green_operands, the fused minimax
    kernel w_isdf._get_chi_minimax_kernel_fused), per rank.

    ``axis`` band-completes both centroid faces once per call (green_operand_program): the left
    ψ rows (nk, μ, s, n) on X alone, F/2 · py, and the right ones on Y alone, F/2 · px, so the
    banks are (px + py)/2 · F (2 F on 2x2, 6 F on 6x6).  The consumer holds the [nk, μ, μ]
    accumulator on the face and one row-pass window (plan_windows: rows near TILE_BYTES of the
    kernel's row_bytes, every local row where they fit).  The run takes ``axis`` where banks and
    consumer fit the room beside V(q) and the faces, else ``face``, whose consumer forms the
    right operand's conjugation inside its own program (one F)."""
    from runtime.tiles import TILE_BYTES
    u = _units(d, P)
    px, py = _mesh_shape(P, mesh_shape)
    lim = BUDGET["local"] if budget is None else float(budget)
    tile = float(TILE_BYTES) if tile_bytes is None else float(tile_bytes)
    nV = 2 if d.sys_dim == 2 else 1
    mu, nb = u["mu"], u["nb"]
    nu = mu // py
    # w_isdf._get_chi_minimax_kernel_fused row_bytes: two parent Greens (GN-PPM's real τ), one
    # output's χ_R and its transform, and the window's ψ row.
    row = C16 * (2 * d.n_parent * d.ns * d.ns * nu + 2 * d.nk * nu + d.n_parent * d.ns * nb)
    window = min(tile, (mu // px) * row)
    consumer = d.nk * u["M"] + window
    residents = nV * u["QM"] + u["F"]
    banks = (px + py) / 2 * u["F"]
    if residents + banks + consumer <= lim:
        return dict(layout="axis", residents=residents, xla=banks + consumer,
                    banks=banks, acc0=d.nk * u["M"], window=window,
                    source=f"axis banks (px+py)/2 F + chi0 [nk, mu, mu] + one {window / GB:.2f} GB "
                           "row window")
    return dict(layout="face", residents=residents, xla=u["F"] + consumer,
                banks=u["F"], acc0=d.nk * u["M"], window=window,
                source=f"face: right conjugation F + chi0 [nk, mu, mu] + one {window / GB:.2f} GB "
                       "row window")


def sigma_sum_layout(d: Deck, P: int, *, budget: float | None = None,
                     mesh_shape: tuple[int, int] | None = None) -> dict:
    """Σ's sum-band operand layout (``subtile_stream.prepare_green_operands``): ``axis``
    (``(px + py)/2 · F`` = ``16·n_par·ns·nb·(mu/px + mu/py)``, O(sqrt(P))) where it fits
    ``budget``, else ``face`` (``F``, O(1))."""
    u = _units(d, P)
    px, py = _mesh_shape(P, mesh_shape)
    lim = BUDGET["local"] if budget is None else float(budget)
    nV = 2 if d.sys_dim == 2 else 1
    mode = str(d.compute_mode or "gn_ppm").strip().lower()
    is_tan = bool(d.n_pole) or mode in ("mpa", "tangential")
    is_ppm = mode in ("gn_ppm", "hl_ppm") and not is_tan
    sig_res = nV * u["QM"] + (2 * u["QM"] if is_ppm else u["QM"]) + u["F"]
    psi_axis = C16 * d.n_parent * d.ns * u["nb"] * (u["mu"] // px + u["mu"] // py)
    pole_ws = 3.5 * u["QM"] if is_ppm else 0.0
    axis_fits = (sig_res + pole_ws + psi_axis) <= lim
    layout = "axis" if axis_fits else "face"
    return dict(
        layout=layout,
        psi_bytes=psi_axis if axis_fits else u["F"],
        psi_axis=psi_axis,
        psi_face=u["F"],
        residents=sig_res,
        scale="O(sqrt(P))" if (axis_fits and P > 1) else "O(1)",
    )


def _p(stage, operands, xla, src_ops, src_xla, ranks):
    return memory.Price(operands=memory.Term(float(operands), source=src_ops),
                        xla=memory.Term(float(xla), source=src_xla), ranks=int(ranks), label=stage)


def vq_1q_bytes(d: Deck, P: int, *, budget: float | None = None) -> float:
    """Post-W22 1-q scanned ``V(q)`` face-finalize peak bytes per rank.

    ``ZetaG._contract_v_face`` keeps ``B`` stationary, updates donated ``V`` in place
    via face-only ``panel_matmul``, and scans ``q = 0..Q-1`` one q-point at a time
    (``_face_step_kernel``): ``2*QM + F`` residents + ``1*M`` active slice +
    ``16*Q*mu*g_tile/P`` ``Z_in`` copy + ``6*16*mu*g_tile/P`` 1-q panels.
    """
    u = _units(d, P)
    fft_ok = bool(d.fft and len(d.fft) == 3 and all(int(x) > 1 for x in d.fft))
    if fft_ok:
        z = zeta_plan(d, P, budget=budget)
        g_tile = int(z.g_tile)
    else:
        g_tile = max(1, min(int(d.ng), int((1 << 30) // max(1, 16 * 6 * u["mu"] // P))))
    return float(
        2.0 * u["QM"] + u["F"] + u["M"]
        + C16 * (d.nq + 6.0) * u["mu"] * g_tile / P
    )


def _sigma_new(d: Deck, P: int, *, static: bool) -> float:
    """The Σ node's new bytes (``ppm_tau_kernel.sigma_pass_bytes``), every local row a cut."""
    from gw.ppm_tau_kernel import sigma_pass_bytes, sigma_row_plan
    from ffi.fft import klead_unfold_scratch_bytes
    px, py = _mesh(P)
    u = _units(d, P)
    sizes = dict(nk=d.nk, n_parent=d.n_parent, n_w=d.nq, nb=u["nb"], nb_sig=_pad(d.nb_qp, P),
                 n_rmu=u["mu"], ns=d.ns, px=px, py=py,
                 partner=int(d.trs and not static), static=static)
    # Orbit cuts are a property of the centroid table; here every ``g``-th local row, at most
    # 256 cuts a rank (the window search is quadratic in the cut count).
    L = u["mu"] // px
    g = max(1, -(-L // 256))
    R, windows = sigma_row_plan(**sizes, cuts=lambda: range(g, L, g))
    price = sigma_pass_bytes(
        **sizes, R=R, passes=len(windows), sum_layout="axis", stores_rows_in_kernel=True,
        scratch=lambda rows: klead_unfold_scratch_bytes(d.kgrid, d.ns, rows * (u["mu"] // py),
                                                        optin=OPTIN_SMEM))
    return price["new"]


@lru_cache(maxsize=4096)
def zeta_plan(d: Deck, P: int, *, budget: float | None = None):
    """The charge μ-batch fit's :class:`gw.gflat_memory_model.MuBatchPlan`, C on the face."""
    from types import SimpleNamespace
    from gw.gflat_memory_model import plan_zeta_route_g
    u = _units(d, P)
    lim = BUDGET["local"] if budget is None else float(budget)
    meta = SimpleNamespace(nk_tot=d.nk, nspinor=d.ns, n_rmu_padded=u["mu"], n_rmu=u["mu"],
                           fft_grid=tuple(d.fft))
    r = (3.0 * d.ng / (4.0 * math.pi)) ** (1.0 / 3.0)
    n_a = max(d.fft)
    n_col = min(math.prod(d.fft) // n_a, math.ceil(1.2 * math.pi * r * r))
    with _quiet():
        z = plan_zeta_route_g(meta=meta, mesh_xy=int(P), n_q_selected=d.nq, ngkmax=d.ng,
                              psi_ngkmax=d.ng, fit_nb=u["nb"], n_col=n_col,
                              n_s=min(n_a, math.ceil(2.4 * r) + 1),
                              budget_gb=lim / GB, psi_face_bytes=u["F"],
                              n_parent=d.n_parent, factor_on_face=True)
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
    from gw.w_isdf import dyson_lu_workspace, dyson_q_chunk, dyson_room, dyson_route_prices
    u = _units(d, P)
    px, py = _mesh_shape(P, mesh_shape)
    local_budget = BUDGET["local"] if budget is None else float(budget)
    dist_budget = BUDGET["distributed"] if budget is None else float(budget)
    ctx1, ctx2 = _platform_contexts(platform)
    M, QM, F, PsiG, n2, mu = u["M"], u["QM"], u["F"], u["PsiG"], u["n2"], u["mu"]
    st = {}
    trace = "memtrace MoS2/hBN 16320 P4, Al2O3 4^3 6000 P4"
    # V(q) stays resident from V(q) to Sigma: one [Q, mu, mu] face stack, two on a slab
    # (sys_dim 2: the long-range channel's own V, W.lr_channels).
    nV = 2 if d.sys_dim == 2 else 1
    # ISDF setup + I/O: gw_jax.load_centroid_wfns.  psi_G_store.gslot.read holds the
    # band-sharded read copy beside the G-sharded slice; a2a_faces' exchange adds its
    # temp and output (one slice each) while forming the two faces.
    load = _p("ISDF load", PsiG + F, 3 * PsiG, "psi(G) G slice + faces",
              f"read copy + face exchange temp/out, 3 psi(G) slices [{trace}]", P)
    st["ISDF load"] = (("only", load),)
    # gw_init's canonical Coulomb all-q validation: compiled programs of 64, 32, ... 1 full-zone
    # q, the widest that fits the room admitted (4 M a q: Al2O3 4^3 took 64 q, 36.9 GB, the run's
    # peak; MoS2/hBN 60k P36 took all 4, 25.6 GB).
    w = validation_width(d, P, budget=local_budget)
    check = _p("Coulomb all-q validation", QM + F, VALIDATION_PER_Q * w * M, "V(q) + faces",
               f"4 M per q, {w} q a program (the widest that fits, floor 1) [{trace}]", P)
    st["Coulomb all-q validation"] = (("only", check),)
    # The report's "ISDF setup + I/O" row is gw_jax.isdf outside zeta, V(q) and restart I/O
    # (production_report): the load and the validation (_finalize_vq_views), so its peak is the
    # larger of the two.
    st["ISDF setup + I/O"] = (("only", max(load, check, key=lambda p: p.bytes())),)
    # zeta_fit.CCT: c_q_from_psi_sm's face GEMM (m = n = mu*ns per parent) forms the pair
    # products on the parents and their full-zone unfold, (nk + n_par) ns^2 M, beside one
    # pair of faces, and returns C on the face (QM).
    st["zeta C = (psi psi)(psi psi)^H"] = (("only", _p(
        "zeta CCT", PsiG + F, QM + (d.nk + d.n_parent) * d.ns ** 2 * M + F,
        "psi(G) slice + faces",
        f"C_q + pair products on nk + n_parent k + face pair [{trace}]", P)),)
    # zeta_fit.cholesky (charge B, rank-truncated pseudo-inverse): whole per q owner under
    # linalg=local (5.5 whole tiles: C, its eigenvectors, the syevd workspace, B), or the
    # mesh eigh's face-tiled pair with the solver's contexts.
    whole_q = -(-d.nq // P)
    st["zeta factor B"] = (
        ("local", _p("zeta factor", PsiG + F + QM, 5.5 * whole_q * n2 + QM,
                     "psi(G) slice + faces + C", f"5.5 whole mu^2 per q owner + B [{trace}]", P)),
        ("distributed", _p("zeta factor", PsiG + F + QM, (3 * d.nq + 2) * M + ctx1 + QM,
                           "psi(G) slice + faces + C",
                           "face-tiled eigh pair (3Q+2) M + contexts + B (model, as W Dyson)", P)))
    z = zeta_plan(d, P, budget=local_budget)
    st["zeta mu-batch"] = (("only", _p("zeta mu-batch", F, z.min_config_bytes - F, "faces",
                                       "plan_zeta_route_g smallest configuration (C on the face)",
                                       P)),)
    # V(q) on route G (isdf.mubatch_v): post-W21 face finalize keeps B stationary
    # (c63a04b6c / 3b0dc64db) and accumulates the Coulomb Gram inside the panel GEMM
    # into donated V (3a4e05a37), so only B, V, faces and the thin g_tile panels stay live.
    q_pad = _pad(d.nq, P)
    st["V(q)"] = (("only", _p("V(q)", 2 * QM + F, 6 * C16 * q_pad * mu * z.g_tile / P,
                              "B + V accumulator + faces",
                              "plan_zeta_route_g G tile (B stationary, in-GEMM V acc), "
                              "6 x 16 Q_pad mu g_tile / P", P)),)
    # chi.exec: the sum-band layout the run takes (chi0_route), beside V(q) and the faces.
    chi = chi0_route(d, P, budget=local_budget, tile_bytes=tile_bytes, mesh_shape=(px, py))
    st["chi0"] = (("only", _p("chi0", chi["residents"], chi["xla"], "V(q) + faces",
                              f"{chi['source']} [{trace}; MoS2/hBN 60k P36]", P)),)
    # W.slice_to_ibz: chi0 still whole-zone beside its q-wedge slice.
    st["W slice to IBZ"] = (("only", _p("W slice to IBZ", nV * QM + F + d.nk * M, QM,
                                        "V(q) + faces + chi0", f"wedge slice [{trace}]", P)),)
    # The distributed route adds cuSOLVERMp's solve workspace outside XLA (w_isdf.dyson_lu_workspace:
    # the measured rows at the layout its plan runs in the run's room, w_isdf.dyson_room) and both
    # cuSOLVERMp contexts (the eigh grid's and the LU grid's), chunking the q axis automatically
    # via w_isdf.dyson_q_chunk when stacking all Q exceeds comfortable room; a mesh cuSOLVERMp
    # refuses leaves the local route (which stages in 1-round P-sized chunks when Q > P).
    contexts = ctx1 + ctx2
    alloc_room = dist_budget - 3 * d.nq * M - F
    q_chunk = dyson_q_chunk(mu, d.nq, P, dist_budget, contexts=contexts,
                            allocator_room=alloc_room)
    try:
        room = dyson_room(mu, d.nq, P, dist_budget, contexts, alloc_room,
                          q_chunk=q_chunk)
        lu_ws = (dyson_lu_workspace(mu, px, py, platform=platform, room=room) if P > 1
                 else memory.Term(source="one rank: no mesh LU"))
    except ValueError:
        lu_ws = None
    loc, dist = dyson_route_prices(mu, d.nq, P, memory.Term(
        contexts, source=f"lxkit.legs {platform} contexts"), lu_ws,
        q_chunk=q_chunk)
    # Beside the solve: the faces and, on a slab, the long-range channel's V (chi0's residents).
    beside = _p("W", F + (nV - 1) * QM, 0.0, "faces + the slab's second V(q)", "", P)
    st["W"] = (("local", loc + beside),) + (
        () if lu_ws is None else (("distributed", dist + beside),))
    if d.persist_w0:
        # gw_jax.persist_w0: V(q) + live W(0) (+ W_probe for PPM) + faces beside one wedge
        # unpack/SlabIO write staging slab (wedge storage avoids full-zone unfold).
        mode = str(d.compute_mode or "gn_ppm").strip().lower()
        n_w_live = 2 if (mode in ("gn_ppm", "hl_ppm") and not d.n_pole) else 1
        st["W persist"] = (("only", _p(
            "W persist", nV * QM + n_w_live * QM + F, QM,
            "V(q) + live W(q) + faces",
            "wedge SlabIO write / canonical unpack staging (1 QM)", P)),)
    # Sigma residents (sigma.exchange / tau_sweep entry): V(q), the W pair (the GN-PPM pole
    # pair in the sweep), faces; tangential holds B in place of the pair (its poles are read
    # by the sweep, below).
    sig_res = nV * QM + (QM if d.n_pole else 2 * QM) + F
    st["Sigma exchange"] = (("only", _p("Sigma exchange", sig_res, _sigma_new(d, P, static=True),
                                        "V(q) + W pair + faces",
                                        "ppm_tau_kernel.sigma_pass_bytes (static)", P)),)
    # gn_ppm.fit: the fitted pole fields and their masks beside the W pair, and the tail
    # coarsening's temp (0.75-2.5 QM measured).
    st["GN-PPM fit"] = (("only", _p("GN-PPM fit", sig_res, 3 * QM, "Sigma residents",
                                    f"pole fields + masks + coarsening temp [{trace}]", P)),)
    # The window executable runs past the kernel's own analytic price by ~0.04 nk Q M
    # (Al2O3 4^3: booked 7.24, measured 11.66 GB; MoS2/hBN 2x2x1: 17.92 / 17.80).
    st["Sigma tau sweep"] = (("only", _p("Sigma tau sweep", sig_res,
                                         _sigma_new(d, P, static=False) + 0.04 * d.nk * d.nq * M,
                                         "V(q) + GN-PPM pole pair + faces",
                                         "ppm_tau_kernel.sigma_pass_bytes + window executable "
                                         f"excess 0.04 nk Q M [{trace}]", P)),)
    if d.n_pole:
        # Tangential Sigma tau (gw.mpa.sigma): the pole-residue factors read once per Sigma
        # call and the W(tau) synthesis in every window executable, on the route the run's own
        # schedule takes (mpa.sigma.tangential_panel_route: replicated pole columns, factors
        # on one mesh axis each, where they fit; else the 2-D face layout, 32 Q mu K / P, in
        # b-parent x c-column panels), priced by its _tangential_resident_bytes /
        # _tangential_panel_cost.  When full-face realize_pair exceeds the tile/room envelope
        # (mpa.sigma.tangential_row_window), W(tau) synthesis + realize_pair runs inside the
        # existing 1D μ-row scan (R rows instead of mu/px), dropping the W pair from 2 QM to
        # 2·16·Q·R·mu/py and workspace from _W_PAIR_TILES·b·M to _W_PAIR_TILES·b·16·R·mu/py.
        tan = _tangential_route(d, P, budget=local_budget - (nV * QM + QM + F))
        row_win = tan["row_window"]
        w_pair = 2 * C16 * d.nq * row_win * (mu // py) if row_win is not None else 2 * QM
        sigma_new = _sigma_new(d, P, static=False)
        floor = w_pair + sigma_new + 0.04 * d.nk * d.nq * M
        ws_total = (tan["workspace"] + w_pair) if row_win is not None else tan["workspace"]
        panel_desc = (f"1D row-window R={row_win}/{mu // px} synthesis panel b={tan['b']} c={tan['c']}"
                      if row_win is not None else f"synthesis panel b={tan['b']} c={tan['c']}")
        st["Sigma tau sweep (tangential)"] = (("only", _p(
            "Sigma tau sweep (tangential)", nV * QM + QM + F + tan["resident"],
            max(ws_total, floor),
            f"V(q) + B + faces + pole factors ({tan['layout']} layout)",
            f"{panel_desc} (mpa.sigma._tangential_panel_cost), "
            f"at least the W pair + row pass [{trace}]", P)),)
    # sigma.exec beyond the sweep (the report's "Sigma other"): the pole synthesis kernel's
    # temp (<= 2.5 QM) and the fit's output beside the pole pair, and the sweep's band-complete
    # psi rows and columns (axis layout when it fits local_budget, else face fallback F).
    sig_sum = sigma_sum_layout(d, P, budget=local_budget, mesh_shape=(px, py))
    psi_sum = sig_sum["psi_axis"] if budget is None else sig_sum["psi_bytes"]
    psi_src = ("axis psi rows/columns" if (budget is None or sig_sum["layout"] == "axis")
               else "face psi fallback F")
    st["Sigma other"] = (("only", _p("Sigma other", sig_res + QM, 2.5 * QM + psi_sum,
                                     "Sigma residents + fitted poles",
                                     f"pole kernel temp 2.5 QM + {psi_src} [{trace}]",
                                     P)),)
    # Sigma Hartree (gw.hartree): the psi(G) wedge sphere over P, then the larger of the
    # density phase (gw.qsgw_density.density_band_chunk boxes) and the V_H matrix sweep
    # (common.mtxel_sweep.sweep_transient_bytes at one k a step: four ket copies of the rank's
    # bands on the G carrier, two nb^2 blocks, and its band-chunk boxes), as
    # hartree._book_density_price / _book_sweep_price book them.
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
    st["Sigma Hartree"] = (("only", _p("Sigma Hartree", sig_res + sphere, max(density, sweep),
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


def host_bytes(d: Deck, P: int, *, budget: float | None = None) -> float:
    """Host bytes per rank: the ζ Z store when the plan keeps it on the host, plus the base."""
    z = zeta_plan(d, int(P), budget=budget)
    return HOST_BASE + (z.store_bytes if z.placement == "host" else 0.0)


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
