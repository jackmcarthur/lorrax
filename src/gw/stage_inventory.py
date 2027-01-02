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
#: Host process/runtime overhead per rank (Python/JAX/cuBLAS/MPI baseline; ``psi(G)``
#: staging is accounted explicitly in ``z_plan.psi_host_bytes``).  The CUDA planner's
#: host share is 0.8 of a Perlmutter GPU node's 256 GB over its 4 ranks, while ROCm/Frontier
#: uses 0.8 of a 512 GiB node over its 8 GCDs (~54.98 GB/rank).
HOST_BASE, HOST_SHARE = 2.0e9, 0.8 * 256e9 / 4
ROCM_HOST_BASE = 7.0e9
ROCM_HOST_SHARE = 0.8 * 512.0 * (1024.0 ** 3) / 8.0


def host_base_for_platform(platform: str = "CUDA") -> float:
    """Default per-rank host runtime overhead for ``platform`` (Frontier ROCm vs Perlmutter CUDA)."""
    from runtime.xla_memory import reference_site_memory
    return float(reference_site_memory(platform or "CUDA")["host_base"])


def host_share_for_platform(platform: str = "CUDA") -> float:
    """Default per-rank host RAM share for ``platform`` (Frontier 8-GCD vs Perlmutter 4-GPU)."""
    from runtime.xla_memory import reference_site_memory
    return float(reference_site_memory(platform or "CUDA")["host_share"])


def default_budget_for_platform(
    platform: str = "CUDA", linalg: str = "auto", *, ranks: int | None = None,
) -> float:
    """Default per-rank device planning budget for ``platform`` and ``ranks``."""
    from lxkit import leg_for_platform
    from runtime.xla_memory import reference_site_memory
    plat = platform or "CUDA"
    leg = leg_for_platform(plat)
    site = reference_site_memory(plat)
    layout = str(linalg or "auto").strip().lower()
    if layout == "distributed":
        base = float(site["budget_distributed"])
        peer_linalg = "distributed"
    else:
        base = float(site["budget_local"])
        peer_linalg = "distributed" if site["budget_local"] == site["budget_distributed"] else "local"
    if ranks is None or int(ranks) <= 4 or not leg.accelerator:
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
    ``"cd"``, ``"tangential"``, ``"x_only"``).  ``persist_w0``: whether ``W0_qmunu`` is
    written to the ISDF tensor file.  ``write_zeta_file``: whether ``tmp/zeta_q.h5`` is
    written (post-W21 ``af81f6017`` can skip it while retaining the tensor file).
    ``ng_zeta``: ζ(G) sphere G-count (``None`` falls back to ``ng``).
    ``band_tail_sets``: orbital sets of the band tail (0: off, 1: W, 2: W and Σ_c).
    ``band_tail_moments``: moment order of the band tail (4 or 5).
    ``band_tail_outside`` / ``band_tail_exact``: outside-space and exact-product corrections.
    ``forces_rpa`` / ``forces_carriers`` / ``forces_only`` / ``force_frequencies``:
    analytic RPA and carrier/exciton force pass controls (:mod:`gw.forces`)."""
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
    band_tail_sets: int = 0
    band_tail_moments: int = 4
    band_tail_outside: bool = False
    band_tail_exact: bool = False
    forces_rpa: bool = False
    forces_carriers: bool = False
    forces_only: bool = False
    force_frequencies: int = 0
    n_occ: int | None = None
    band_tail_indicators: bool = False
    forces_outside: bool = False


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
    leg = leg_for_platform(platform or "CUDA")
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


def effective_linalg_resident_peak(
    *,
    psi_dev_bytes: float = 0.0,
    faces_bytes: float = 0.0,
    m_bytes: float,
    n_q: int,
    ranks: int,
    is_cuda: bool = True,
    ctx_bytes: float = 0.0,
    linalg: str | None = None,
    tiles_mesh: bool = True,
    budget_bytes: float | None = None,
) -> float:
    """Effective per-rank resident ``eigh`` peak (bytes), avoiding unconditional cuSOLVERMp ctx tax.

    Under ``linalg != "distributed"``, local-batch ``eigh`` runs with zero
    distributed provider context (``ctx_bytes = 0``).  When mesh-tiled and
    eligible (not ``n_q < ranks`` with ``5.5 * n^2 > 3 GiB``), returns
    ``min(local_peak_with_0_ctx, dist_peak_with_ctx)`` matching
    :mod:`gw.isdf_fitting` so small/medium runs are never pushed into host-staged
    CCT or Tier-3 ``host_passes`` by an unpaid 3.6 GB cuSOLVERMp context.
    """
    nq = max(1, int(n_q))
    p = max(1, int(ranks))
    m = max(0.0, float(m_bytes))
    n2 = float(p) * m
    qm = float(nq) * m
    psi_dev = max(0.0, float(psi_dev_bytes))
    faces = max(0.0, float(faces_bytes))
    ctx = max(0.0, float(ctx_bytes))
    from distrib_la import distributed_tile_multiplier
    dist_mult = distributed_tile_multiplier(bool(is_cuda), "eigh", n_q=nq)
    dist_peak = psi_dev + faces + qm + dist_mult * m + ctx
    if linalg is None:
        linalg_mode = "distributed" if (memory.force_distributed_la() and p > 1) else "auto"
    else:
        linalg_mode = str(linalg).strip().lower()
    if linalg_mode == "distributed" or not bool(tiles_mesh):
        return dist_peak
    single_ws = 5.5 * n2
    try:
        import distrib_la as _dla
        _single_dist_bytes = float(getattr(_dla, "SINGLE_MATRIX_DISTRIBUTE_BYTES", float(3 << 29)))
    except ImportError:
        _single_dist_bytes = float(3 << 29)
    if nq < p and single_ws > float(_single_dist_bytes):
        return dist_peak
    q_per_rank = max(1, (nq + p - 1) // p)
    base = psi_dev + faces + 2.0 * qm
    if budget_bytes is not None and float(budget_bytes) > 0.0:
        avail = float(budget_bytes) - base
        if avail < single_ws:
            return dist_peak
        k_fit = max(1, min(q_per_rank, int(avail // max(single_ws, 1.0))))
        local_ws = float(k_fit) * single_ws
    else:
        local_ws = float(q_per_rank) * single_ws
    local_peak = base + local_ws
    if budget_bytes is not None and float(budget_bytes) > 0.0 and local_peak > float(budget_bytes):
        return dist_peak
    return min(local_peak, dist_peak)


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


#: Independent G-space fields per orbital set stored sharded across ``P`` ranks on the
#: ``2*G_zeta`` sphere (42 real-equivalent fields: 39 independent Theta + 3 constant),
#: unsharded Stage-1 orbital-sweep R-box accumulator channels (``5 * 16 = 80`` float64 fields
#: per set in ``band_tail_orbitals._empty_tables_carry_program``), and the atoms' orbital values,
#: bases and kernels in units of the whole real grid / ``P`` (20 GB on 4 ranks for 368 atoms on
#: 120 x 180 x 240 points: 480 local functions and 552 basis functions per atom, for a tolerance of 1e-5).
BAND_TAIL_TABLES = 42
BAND_TAIL_RBOX_TABLES = 80
BAND_TAIL_BASES = 1900
#: Independent G-space fields held by the Stage-2 sharded electron pull accumulator
#: (``101`` real-equivalent fields on the ``2*G_zeta`` sphere, sharded across ``P`` ranks).
BAND_TAIL_ACC_FIELDS = 101
#: Plane-slab working tile bounds for G-sharded real-space transforms:
#: ``BAND_TAIL_SLAB_CEIL`` caps Stage-1 orbital-sweep R-box tables (256-512 MiB);
#: ``BAND_TAIL_PLANE_SLAB_CEIL`` scales Arch P-G plane-block slabs (1 GiB on 40GB, 2 GiB on 80GB).
BAND_TAIL_SLAB_FLOOR = 256 << 20
BAND_TAIL_SLAB_CEIL = 512 << 20
BAND_TAIL_PLANE_SLAB_CEIL = 2 << 30
BAND_TAIL_SLAB_FRAC = 0.04
#: Shared HBM/host residency fractions & row-super-tile bounds (locked with ``gw.band_tail*``).
BAND_TAIL_STORED_DEV_FRAC = 0.15
BAND_TAIL_V_DEV_FRAC = 0.06
BAND_TAIL_R_SUPER_FLOOR = 512 << 20
BAND_TAIL_R_SUPER_CEIL = 4 << 30
BAND_TAIL_R_SUPER_FRAC = 0.08
#: Rows of the fields times the four matrices of the electron pull.  Every tile of rows, here and above, sends the
#: fields of a mesh column once.  Between nodes that hides behind the products from about 3 GB on.
BAND_TAIL_TURNED_CEIL = 4 << 30
BAND_TAIL_TURNED_FRAC = 0.1
#: Share of the device budget up to which the orbital tables of all planes are kept for all tiles of rows.
BAND_TAIL_KEPT_FRAC = 0.1
BAND_TAIL_FFT_TILE_FRAC = 0.14
BAND_TAIL_HOST_CAP_FRAC = 0.75
BAND_TAIL_PARK_HOST_FRAC = 0.375
#: ``gw.forces``: what stays free where a stack is kept on the devices, this share of the budget and room for so many matrices.
FORCES_FREE, FORCES_RESERVE = 0.4, 60
#: The closure of the forces: if this part of the budget is free it takes the whole budget as its room, else as much less.
FORCES_CLOSURE_FREE = 0.65
#: Share of what is free that the pull of the atoms done in one pass over the fields may take: on its way between the ranks it
#: takes 1.4 times as much again (15.5 GB beside 10.8 GB, 46 atoms per device).  Share of the room for the matrices of those
#: that a rank works on at a time.
FORCES_PASS_FRAC, FORCES_ATOMS_FRAC = 0.42, 0.25
#: What the closure keeps of the atoms, in the units of ``BAND_TAIL_BASES`` and measured with 368 atoms on 4 ranks: their bases,
#: and these with the local functions and the powers of the projectors.
FORCES_BASES, FORCES_ATOMS = 690, 1140


def _kept_tables_bytes(
    n_sets: int, n_r: float, slab_cap: float, tiles: float, budget: float, *, ch_per_set: int = 66,
) -> float:
    """The 66 (or 174 for 5-moment) real channels per set on the whole grid, where ``gw.band_tail_fields.moment_program`` keeps them."""
    whole = 8.0 * float(ch_per_set) * float(n_sets) * float(n_r)
    return whole if (tiles > 1.0 and slab_cap < whole <= BAND_TAIL_KEPT_FRAC * budget) else 0.0


def _closure_work_bytes(*, face: float, fields: float, n_sets: int, right: float, kept: float, slab: float,
                        tile: float, n_faces_out: int | None = None) -> dict:
    """Device bytes of the closure's three steps beside the orbital tables and V, for one q.

    ``fields``: the rows of zeta, the fields made of them, the frame ``h, h^-1``.  ``moments``: the fields, ``h``, the
    ``n_faces_out`` (default ``4 n_sets``) results, a tile of ``right`` factors, the ``kept`` tables of all planes,
    three slabs of planes in the transforms and the panels of waves.  ``matrices``: ``FACES_PER_Q`` faces, everything
    else waits on the host.
    Measured: 16.3 GB beside the fields and the results for 20,000 vectors and 16.8 GB for 50,000 on 16 GPUs.
    """
    from .band_tail_algebra import FACES_PER_Q
    out_cnt = (4 * n_sets) if n_faces_out is None else int(n_faces_out)
    return dict(fields=2.0 * face + 2.0 * fields + tile,
                moments=(1.0 + float(out_cnt)) * face + fields + right + kept + 3.0 * slab + tile,
                matrices=float(FACES_PER_Q) * face)


def _orbital_tables_rbox_bytes(n_sets: int, n_r: float, acc_cap: float) -> float:
    """Stage-1 orbital-sweep R-box peak matching ``band_tail_orbitals.OrbitalBlocks.tables``.

    Regime A carries compressed ``(1, n_sets, n_ch, n_r)`` when ``<= acc_cap``; Regime B
    carries sharded ``theta_G (O(N_{2z}/P))`` with an even channel tile ``ch_blk >= 2``
    (at least ``16 * n_sets * n_r`` bytes for one complex-paired FFT tile).
    """
    rbox_full = 8.0 * float(BAND_TAIL_TABLES) * float(n_sets) * float(n_r)
    if rbox_full <= float(acc_cap):
        return rbox_full
    return max(float(acc_cap), 16.0 * float(n_sets) * float(n_r))


def _band_tail_need_spatial_sym(d: Deck) -> bool:
    """Whether Stage-1 orbital tables require full-box spatial symmetrization (2x R-box peak).

    Matches ``gw.band_tail_crystal._prepare_k_star``: spatial symmetrization runs when
    ``n_parent < nk`` and the reduction exceeds pure time-reversal pairing of ``kgrid``.
    """
    nk = max(1, int(d.nk))
    n_par = max(1, int(d.n_parent))
    if nk <= 1 or n_par >= nk:
        return False
    if not bool(d.trs):
        return True
    kg = tuple(max(1, int(x)) for x in d.kgrid) if len(d.kgrid) == 3 else (nk, 1, 1)
    n_trim = 1
    for ki in kg:
        n_trim *= 2 if (ki % 2 == 0) else 1
    n_trs_min = (nk + n_trim) // 2
    return n_par < n_trs_min


def band_tail_plan(
    d: Deck,
    P: int,
    *,
    mesh_shape: tuple[int, int] | None = None,
    tile_bytes: float = 2.0**30,
    budget_bytes: float = 0.0,
    resident_bytes: float = 0.0,
    host_budget_bytes: float | None = None,
    is_cpu: bool = False,
    linalg: str = "auto",
    need_spatial_sym: bool | None = None,
) -> dict:
    """Per-rank HBM, Host RAM, and total scratch-disk estimate for ``gw.band_tail``.

    Models both Stage 1 (``build_band_tail``: two-regime compressed orbital-sweep tables
    bounded by ``slab_cap`` + ``O(N_{2z}/P)`` G-sharded ``theta_G`` with G-space crystal
    symmetrization + sharded atoms, stored-band moments, closure + deferred-Set-1
    ``static_stage``/``trial_stage``, ``v_screen`` store, mirror-half Hermitian parked
    ``held`` + optional ``fields``) and Stage 2 (``finish_band_tail``: frame recomputation
    from live ``V_q``, ``pole_stage``, 3 common-pole residue stores + 4 ``low`` stores when
    ``band_tail_sets == 2``, and slimmed sharded ``crystal`` + G-sharded ``acc_G``).
    """
    from common.stage_plan import choose_q_batch_width
    from runtime.tiles import static_cap_bytes
    from .band_tail_algebra import FACES_PER_Q, MATRICES_PER_Q

    n_sets = max(1, int(d.band_tail_sets))
    five = int(getattr(d, "band_tail_moments", 4)) == 5
    use_outside = bool(getattr(d, "band_tail_outside", False)) and n_sets >= 2
    use_exact = bool(getattr(d, "band_tail_exact", False)) and n_sets >= 2
    use_indicators = bool(getattr(d, "band_tail_indicators", False)) and n_sets >= 2
    ind_spread = use_indicators and five
    ind_outside = use_indicators and use_outside
    n_mom = 5 if five else 4
    px, py = _mesh_shape(P, mesh_shape)
    u = _units(d, P, mesh_shape=mesh_shape)
    real = 0.5 if all(int(n) <= 2 for n in d.kgrid) else 1.0
    M, QM, mu = float(u["M"]), float(u["QM"]), float(u["mu"])
    ng_z = int(d.ng_zeta or d.ng)
    n_r = float(math.prod(d.fft))
    n_2zeta = min(n_r, 8.0 * float(ng_z))
    spatial_sym = (
        _band_tail_need_spatial_sym(d) if need_spatial_sym is None else bool(need_spatial_sym)
    )

    # G-sharded theta_G (42, or 42 + 108 = 150 for 5-moment, fields * 8 * n_2zeta / P per set),
    # sharded O(N_at/P) Atoms (scaled 1.5x for 4 kernels + _SPHERE_MARGIN_FIVE + N_LONG=84),
    # slimmed crystal keep, and G-sharded Stage-2 acc_G (101, +105 for 5-moment, +5 for outside).
    atoms_sharded = 8.0 * n_r * float(BAND_TAIL_BASES) * (1.5 if five else 1.0) / float(P)
    theta_fields = BAND_TAIL_TABLES + (108 if five else 0)
    theta_g_bytes = 8.0 * n_2zeta * float(theta_fields * n_sets) / float(P)
    fft_tables = theta_g_bytes + atoms_sharded
    crystal_keep = atoms_sharded if n_sets >= 2 else 0.0
    acc_fields = (
        BAND_TAIL_ACC_FIELDS + (105 if five else 0) + (5 if use_outside else 0)
        + ((BAND_TAIL_ACC_FIELDS + 105) if ind_spread else 0)
        + (26 if ind_outside else 0)
    )
    acc_bytes = float(acc_fields) * 8.0 * n_2zeta / float(P) if n_sets >= 2 else 0.0

    # Host RAM caps, remaining HBM budget, unclamped orbital-table cap (band_tail_orbitals.tables),
    # and tile_bytes-bounded plane-slab cap (band_tail_fields._plane_slab_cap_bytes).
    eff_budget = float(budget_bytes) if float(budget_bytes) > 0.0 else float(32 << 30)
    avail_hbm = max(0.0, eff_budget - max(0.0, float(resident_bytes)))
    acc_cap = float(static_cap_bytes(
        BAND_TAIL_SLAB_FRAC,
        floor=BAND_TAIL_SLAB_FLOOR,
        ceil=BAND_TAIL_SLAB_CEIL,
        budget_bytes=eff_budget,
    ))
    plane_slab_cap = float(static_cap_bytes(
        BAND_TAIL_SLAB_FRAC,
        floor=BAND_TAIL_SLAB_FLOOR,
        ceil=BAND_TAIL_PLANE_SLAB_CEIL,
        budget_bytes=eff_budget,
    ))
    slab_cap = (
        min(plane_slab_cap, float(tile_bytes))
        if (0.0 < float(tile_bytes) < float(1 << 30))
        else plane_slab_cap
    )
    slab_tile = min(8.0 * n_r * float(BAND_TAIL_TABLES), slab_cap)

    # Stage-1 two-regime orbital-sweep accumulator in band_tail_orbitals.OrbitalBlocks.tables
    # and band_tail_fifth.orbital_tables: Regime A carries compressed R-box when <= acc_cap;
    # Regime B carries sharded G-space (O(N_{2z}/P)) with ch_blk >= 2 (at least 16 * n_sets * n_r).
    orbital_tables_rbox = _orbital_tables_rbox_bytes(n_sets, n_r, acc_cap)
    fifth_carry_g = 0.0
    if five:
        fifth_rbox_full = 8.0 * 105.0 * float(n_sets) * float(n_r)
        fifth_rbox = (
            fifth_rbox_full if fifth_rbox_full <= acc_cap
            else max(acc_cap, 16.0 * float(n_sets) * float(n_r))
        )
        orbital_tables_rbox = max(orbital_tables_rbox, fifth_rbox)
        if fifth_rbox_full > acc_cap:
            fifth_carry_g = 8.0 * n_2zeta * 108.0 * float(n_sets) / float(P)

    finite_host = (
        (not is_cpu)
        and host_budget_bytes is not None
        and math.isfinite(float(host_budget_bytes))
        and float(host_budget_bytes) > 0.0
    )
    h_cap_75 = BAND_TAIL_HOST_CAP_FRAC * float(host_budget_bytes) if finite_host else None
    # Matches band_tail._should_park_to_disk: half of the 0.75 host-spill headroom (0.375).
    h_cap_park = BAND_TAIL_PARK_HOST_FRAC * float(host_budget_bytes) if finite_host else None

    # Match band_tail.matrix_store(..., waits=False): V~ stays on device only when
    # < BAND_TAIL_V_DEV_FRAC (6%) of remaining HBM; else spills to host or disk.
    v_on_device = (avail_hbm > 0.0) and (QM < BAND_TAIL_V_DEV_FRAC * avail_hbm)
    if v_on_device:
        v_screen_tier = "device"
    elif h_cap_75 is not None and QM > h_cap_75:
        v_screen_tier = "disk"
    else:
        v_screen_tier = "host"
    v_scr_host = QM if v_screen_tier == "host" else 0.0
    v_scr_disk = QM if v_screen_tier == "disk" else 0.0

    # Stage 1 stored-band moments (n_mom * n_sets * QM): stays on device when
    # < BAND_TAIL_STORED_DEV_FRAC (15%) of stage-entry avail_hbm, else host/disk.
    # One q of real functions is kept in float64, by the same rule for its place.
    stored_share = 0.5 if (real < 1.0 and int(d.nq) == 1) else 1.0
    stored_b = float(n_mom) * float(n_sets) * QM * stored_share
    stored_on_device = (avail_hbm > 0.0) and (stored_b < BAND_TAIL_STORED_DEV_FRAC * stored_share * avail_hbm)
    if stored_on_device:
        stored_tier = "device"
    elif h_cap_75 is not None and stored_b > h_cap_75:
        stored_tier = "disk"
    else:
        stored_tier = "host"
    stored_dev = stored_b if stored_on_device else 0.0
    stored_host = stored_b if stored_tier == "host" else 0.0
    stored_disk = stored_b if stored_tier == "disk" else 0.0

    # Stage-1->Stage-2 parking (all 5 levers, locked with gw.band_tail.build_band_tail):
    # - (h_sub, h_inv) recomputed from live V_q in Stage 2 (0 parked);
    # - weak + change (+ window when n_sets >= 2) = 3/7 (4-moment) or 4/9 (5-moment) Hermitian faces,
    #   plus 3 Hermitian faces for group.outside when band_tail_outside=True,
    #   mirror-half packed on square meshes Px == Py (B >= 2);
    # - real TRIM grids (single-q AND multi-q) park natively as float64 (real_park = 0.5);
    # - the fields too; where they do not fit in host memory and zeta is in a file, Stage 2 makes them anew.
    real_park = 0.5 if real < 1.0 else 1.0
    herm_factor = 0.5 if (px == py and int(u["mu"]) // max(1, px) >= 2) else 1.0
    n_held_raw = float(n_mom - 1) + (float(n_mom) if n_sets >= 2 else 0.0) + (3.0 if use_outside else 0.0)
    n_held = herm_factor * n_held_raw
    fields_park = 0.0 if n_sets < 2 else C16 * float(d.nq) * mu * ng_z / float(P)
    park_b = real_park * (float(n_held) * QM + fields_park)
    room_park = None if h_cap_park is None else h_cap_park - v_scr_host - crystal_keep
    if bool(d.write_zeta_file) and room_park is not None and park_b > room_park:
        park_b = real_park * float(n_held) * QM
    park_to_disk = room_park is not None and park_b > room_park
    park_host = 0.0 if park_to_disk else park_b
    park_disk = park_b if park_to_disk else 0.0

    # Stage-1 exact filled-pairs (band_tail_filled): sharded O(1/P) psi & at + work tile +
    # N_q==1 fused zero-rows vs N_q>1 3-tier rows/S stores.
    filled_persist_dev = filled_work_ws = filled_store_host = filled_store_disk = 0.0
    if use_exact:
        n_occ_eff = (
            max(1, int(d.n_occ))
            if (getattr(d, "n_occ", None) is not None and int(d.n_occ) > 0)
            else max(1, min(int(d.nb_qp), int(d.nb)))
        )
        n_occ_pad = _pad(n_occ_eff, P)
        filled_psi = C16 * float(d.nk) * float(n_occ_pad) * float(d.ns) * float(d.ng) / float(P)
        filled_at = C16 * float(d.nk) * float(n_occ_pad) * float(d.ns) * mu / float(P)
        filled_room = float(static_cap_bytes(0.15, floor=1 << 30, ceil=6 << 30, budget_bytes=eff_budget))
        every_f = 16.0 * n_r * float(d.ns * d.ns)
        stream_f = every_f * float(d.nk) > 0.5 * filled_room
        size_f1 = every_f * (2.0 if stream_f else float(d.nk)) + 16.0 * n_r * (3.0 + 2.0 * float(d.ns * d.ns))
        n_loc_f = max(1, -(-int(mu) // int(P)))
        filled_work_ws = max(size_f1, min(float(n_loc_f) * size_f1, filled_room), 2.0 * real * M)
        filled_store_dev = 0.0
        if int(d.nq) > 1:
            filled_store_b = C16 * real * float(d.nq) * mu * float(ng_z) / float(P) + real * QM
            filled_rows_cap = float(static_cap_bytes(1.0 / 6.0, floor=1 << 30, ceil=16 << 30, budget_bytes=eff_budget))
            dev_cap_f = min(filled_rows_cap, max(0.0, 0.5 * avail_hbm - filled_psi - filled_at - filled_work_ws))
            if avail_hbm > 0.0 and filled_store_b <= dev_cap_f:
                filled_store_dev = filled_store_b
            elif h_cap_75 is not None and (stored_host + v_scr_host + park_host + crystal_keep + filled_store_b) > h_cap_75:
                filled_store_disk = filled_store_b
            else:
                filled_store_host = filled_store_b
        filled_persist_dev = filled_psi + filled_at + filled_store_dev

    s1_host = stored_host + v_scr_host + park_host + crystal_keep + filled_store_host
    s1_disk = stored_disk + v_scr_disk + park_disk + filled_store_disk

    # Stage 2 coordinated allocation of 3 (or 4 for 5-moment) common-pole residues (waits=True -> host/disk)
    # plus 4 (or 5 for 5-moment) low-moment stores when n_sets >= 2 (waits=False -> device if < 6% dev_left,
    # else host/disk), plus 7 exact.stores (waits=True) and exact.rows when band_tail_exact=True.
    # park_host is still resident at Stage 2 entry (matching finish_band_tail).
    cum_h = park_host
    s2_stores_host = 0.0
    s2_stores_disk = 0.0
    low_dev = 0.0
    n_res_stores = 4 if five else 3
    for _ in range(n_res_stores):
        if h_cap_75 is not None and (cum_h + QM) > h_cap_75:
            s2_stores_disk += QM
        else:
            cum_h += QM
            s2_stores_host += QM
    if n_sets >= 2:
        dev_left = max(0.0, avail_hbm - crystal_keep - acc_bytes)
        for _ in range(n_mom + (5 if ind_spread else 0)):
            if dev_left > 0.0 and QM < BAND_TAIL_V_DEV_FRAC * dev_left:
                low_dev += QM
                dev_left = max(0.0, dev_left - QM)
            elif h_cap_75 is not None and (cum_h + QM) > h_cap_75:
                s2_stores_disk += QM
            else:
                cum_h += QM
                s2_stores_host += QM
    exact_rows_dev = 0.0
    if use_exact:
        for _ in range(7):
            if h_cap_75 is not None and (cum_h + QM) > h_cap_75:
                s2_stores_disk += QM
            else:
                cum_h += QM
                s2_stores_host += QM
        exact_rows_b = 7.0 * (4.0 if real < 1.0 else 8.0) * float(d.nq) * mu * float(ng_z) / float(P)
        exact_rows_cap = float(static_cap_bytes(
            1.0 / 6.0, floor=1 << 30, ceil=16 << 30, budget_bytes=eff_budget,
        ))
        if avail_hbm > 0.0 and exact_rows_b <= exact_rows_cap:
            exact_rows_dev = exact_rows_b
        elif h_cap_75 is not None and (cum_h + exact_rows_b) > h_cap_75:
            s2_stores_disk += exact_rows_b
        else:
            cum_h += exact_rows_b
            s2_stores_host += exact_rows_b
    s2_host = park_host + s2_stores_host
    s2_disk = park_disk + s2_stores_disk

    # Stage 1 live peaks: the fields, the loop over the moments (tiles of rows of static_cap_bytes(0.08,
    # 512 MiB..4 GiB)), the matrices of W with those of the external states and the orbital tables on the host.
    fields_1q = C16 * real * mu * ng_z / float(P)
    n_mom_faces = n_mom * n_sets + (3 if use_outside else 0)
    untiled_r = C16 * real * mu * ng_z * float(n_mom_faces) / float(P)
    r_super_cap = float(static_cap_bytes(
        BAND_TAIL_R_SUPER_FRAC,
        floor=BAND_TAIL_R_SUPER_FLOOR,
        ceil=BAND_TAIL_R_SUPER_CEIL,
        budget_bytes=eff_budget,
    ))
    if 0.0 < float(tile_bytes) < float(1 << 30):
        r_super_cap = min(r_super_cap, float(tile_bytes))
    steps = _closure_work_bytes(
        face=real * M, fields=fields_1q, n_sets=n_sets, right=min(untiled_r, r_super_cap),
        kept=_kept_tables_bytes(
            n_sets, n_r, slab_cap, untiled_r / r_super_cap, eff_budget,
            ch_per_set=(174 if five else 66)),
        slab=slab_tile, tile=float(tile_bytes), n_faces_out=n_mom_faces)
    s1_dense = max(steps["matrices"], 5.0 * M)
    sym_g_ws = min(float(128 << 20), 16.0 * n_2zeta * 18.0) if spatial_sym else 0.0
    outside_s1_hbm = 480.0 * n_r if use_outside else 0.0
    outside_grids_b = 64.0 * n_r if use_outside else 0.0
    s1_orbitals = (
        max(orbital_tables_rbox, theta_g_bytes if spatial_sym else 0.0)
        + theta_g_bytes
        + fifth_carry_g
        + sym_g_ws
    )
    # V~ gets its place when it is made, at the end of the matrix stage; the tables stay for the q that follow.
    s1_closure = stored_dev + outside_s1_hbm + filled_persist_dev + max(
        fft_tables + max(steps["fields"], steps["moments"], filled_work_ws),
        s1_dense + (fft_tables if int(d.nq) > 1 else 0.0),
    )
    s1_hbm = max(s1_orbitals, s1_closure)

    # Stage 2 (finish_band_tail): restored sharded crystal + acc_G + device-resident low
    # stores plus max(pole_stage, pull, exact_finish) when n_sets == 2.
    s2_dense = (float(FACES_PER_Q) * real + (6.0 * real if n_sets >= 2 else 0.0)
                + (10.0 * real if ind_spread else 0.0)) * M
    n_pull_faces = float(n_mom) + (2.0 if use_outside else 0.0)
    n_live_pull_faces = n_pull_faces + (5.0 if ind_spread else 0.0) + (3.0 if ind_outside else 0.0)
    turned = min(n_pull_faces * fields_1q, float(static_cap_bytes(
        BAND_TAIL_TURNED_FRAC, ceil=BAND_TAIL_TURNED_CEIL, budget_bytes=eff_budget)))
    s2_pull = (
        n_live_pull_faces * real * M + slab_tile + 2.0 * float(tile_bytes) + fields_1q + turned
        if n_sets >= 2 else 0.0
    )
    exact_finish_hbm = 0.0
    if use_exact:
        n_grid_exact = 0.422 * n_r
        n_loc = max(1, -(-int(mu) // int(P)))
        psi_c64 = 8.0 * float(d.nk) * float(u["nb_g"]) * float(d.ns) * float(d.ng) / float(P)
        at_mu_c64 = 8.0 * float(d.nk) * float(u["nb_g"]) * float(d.ns) * mu / float(P)
        ext_c64 = 8.0 * float(d.nk) * float(d.nb_qp) * float(d.ns) * float(d.ng)
        ext_mu_c64 = 16.0 * float(d.nk) * float(d.nb_qp) * float(d.ns) * mu / float(P)
        size_b1 = 8.0 * (
            float(d.ns * d.ns) * (6.0 + 12.0)
            + float(d.nq) * 8.0 * (0.5 if real < 1.0 else 1.0)
        ) * n_grid_exact
        exact_work_cap = float(static_cap_bytes(
            0.15, floor=1 << 30, ceil=6 << 30, budget_bytes=eff_budget,
        ))
        exact_finish_hbm = (
            psi_c64 + at_mu_c64 + ext_c64 + ext_mu_c64
            + max(size_b1, min(float(n_loc) * size_b1, exact_work_cap))
        )
    s2_hbm = (
        crystal_keep + acc_bytes + low_dev + outside_grids_b + exact_rows_dev
        + max(s2_dense, s2_pull, exact_finish_hbm)
    )
    hbm_bytes = max(s1_hbm, s2_hbm)

    # Dense-algebra route prediction matching band_tail.py -> algebra.group_width
    # (static 0.8 * budget room and float64 when all q-points are real TRIM).
    route_dtype = "float64" if real < 1.0 else "complex128"
    force_dist = (
        str(linalg or "auto").strip().lower() == "distributed"
        or bool(memory.force_distributed_la())
    )
    q_width = (
        1 if force_dist
        else int(choose_q_batch_width(
            int(d.nq), int(u["mu"]), int(P), 0.8 * eff_budget,
            matrices_per_q=MATRICES_PER_Q, dtype=route_dtype,
        ))
    )
    bt_route = "local-batch" if q_width > 1 else "distributed-face"
    elem_b = 8.0 if real < 1.0 else 16.0
    bt_route_ws = (
        (float(MATRICES_PER_Q) * float(q_width) / float(P) + 2.0) * mu * mu * elem_b
        if q_width > 1
        else float(FACES_PER_Q) * mu * mu * elem_b / float(P)
    )

    if s1_hbm >= s2_hbm:
        if s1_orbitals > s1_closure:
            parts = {
                "orbital tables (bounded tile)": orbital_tables_rbox,
                "sharded G-tables (/P)": theta_g_bytes + sym_g_ws,
            }
            scaling = "O(N_r/P)"
        else:
            parts = {
                "dense algebra, 1 q": s1_dense,
                "fields [mu,G]/P": steps["fields"],
                "moments, right factors [mu,G]/P": steps["moments"],
                "sharded G-tables & atoms (/P)": fft_tables,
                "stored-band moments": stored_dev,
            }
            scaling = "O(N_r/P)"
    else:
        parts = {
            "dense algebra, 1 q": s2_dense,
            "electron pull [mu,G]/P": s2_pull,
            "sharded G-tables & atoms (/P)": crystal_keep + acc_bytes,
            "low-moment stores": low_dev,
        }
        scaling = "O(N_r/P)"
    bottleneck = max(parts, key=parts.get)

    host_bytes = max(s1_host, s2_host)
    disk_bytes_total = max(s1_disk, s2_disk) * float(P)
    return dict(
        hbm_bytes=float(hbm_bytes),
        s1_hbm_bytes=float(s1_hbm),
        s1_orbitals_hbm_bytes=float(s1_orbitals),
        s2_hbm_bytes=float(s2_hbm),
        orbital_tables_rbox_bytes=float(orbital_tables_rbox),
        need_spatial_sym=bool(spatial_sym),
        stored_dev_bytes=float(stored_dev),
        stored_tier=stored_tier,
        low_dev_bytes=float(low_dev),
        r_super_cap_bytes=float(r_super_cap),
        slab_tile_bytes=float(slab_tile),
        turned_bytes=float(turned),
        park_bytes=float(park_b),
        n_held=float(n_held),
        bottleneck=bottleneck,
        host_bytes=float(host_bytes),
        s2_host_bytes=float(s2_host),
        disk_bytes=float(disk_bytes_total),
        screening_disk_bytes=float((park_disk + v_scr_disk) * float(P)),
        scaling=scaling,
        v_screen_tier=v_screen_tier,
        park_to_disk=bool(park_to_disk),
        q_per_group=int(q_width),
        route=bt_route,
        route_workspace_bytes=float(bt_route_ws),
    )


def band_tail_bytes(
    d: Deck,
    P: int,
    *,
    mesh_shape: tuple[int, int] | None = None,
    tile_bytes: float = 2.0**30,
    budget_bytes: float = 0.0,
    resident_bytes: float = 0.0,
) -> tuple[float, str]:
    """Per-rank HBM floor of the band tail beside resident psi and V, and its largest part."""
    est = band_tail_plan(
        d, P, mesh_shape=mesh_shape, tile_bytes=tile_bytes,
        budget_bytes=budget_bytes, resident_bytes=resident_bytes,
    )
    return float(est["hbm_bytes"]), str(est["bottleneck"])


def forces_plan(
    d: Deck,
    P: int,
    *,
    mesh_shape: tuple[int, int] | None = None,
    tile_bytes: float = 2.0**30,
    budget_bytes: float = 0.0,
    resident_bytes: float = 0.0,
    host_budget_bytes: float | None = None,
    is_cpu: bool = False,
    linalg: str = "auto",
    for_min_p: bool = False,
    n_tau: int | None = None,
    n_line: int | None = None,
) -> dict:
    """Per-rank HBM, Host RAM, and scratch-disk estimate for ``gw.forces``.

    Models persistent pools (``fields_dev``, ``orbitals_dev``, the atoms, and the ``Stack`` pool of
    ``(2*N_tau + 10) * QM_eff`` for ground-state RPA forces or
    ``(2*N_tau + 2*N_line + 21) * QM_eff`` with carriers/excitons; the 8 or 16 moments wait on the
    host), peak HBM across the 4 sub-stages (``forces.orbitals``, ``forces.matrices``, ``forces.bands``,
    ``forces.closure``), and host peak per rank (stacks, moments, what is set aside).
    See ``docs/architecture/forces.md``.
    """
    from common.stage_plan import choose_q_batch_width
    from runtime.tiles import static_cap_bytes
    from .band_tail_algebra import MATRICES_PER_Q

    p_ranks = max(1, int(P))
    carriers = bool(d.forces_carriers)
    use_forces_outside = bool(getattr(d, "forces_outside", False)) and bool(d.forces_rpa)
    n_sets = 2 if carriers else 1
    u = _units(d, p_ranks, mesh_shape=mesh_shape)
    real = 0.5 if all(int(n) <= 2 for n in d.kgrid) else 1.0
    M, mu = float(u["M"]), float(u["mu"])
    M_eff = real * M
    QM_eff = float(d.nq) * M_eff
    ng_z = int(d.ng_zeta or d.ng)
    n_r = float(math.prod(d.fft))
    n_2zeta = min(n_r, 8.0 * float(ng_z))
    nb_face, nb_g = int(u["nb_face"]), int(u["nb_g"])

    n_nu_eff = int(d.force_frequencies) if int(d.force_frequencies) > 0 else 14
    n_tau_eff = (
        max(1, int(n_tau))
        if n_tau is not None
        else max(12, min(32, 12 + (n_nu_eff + 3) // 4))
    )
    n_line_eff = (
        max(0, int(n_line))
        if n_line is not None
        else (12 if carriers else 0)
    )
    px, py = _mesh_shape(p_ranks, mesh_shape)
    herm_factor = 0.5 if (px == py and int(u["mu"]) // max(1, px) >= 2) else 1.0
    n_stacks = (2 * n_tau_eff + 2 * n_line_eff + 21) if carriers else (2 * n_tau_eff + 10)
    # Closure + stored moments (8 or 16 Hermitian faces, +2 local closures for rpa_forces_outside)
    # are waits=True Host/Disk Stacks -> mirror-half packed.
    moments_host = herm_factor * (8.0 * n_sets + (2.0 if use_forces_outside else 0.0)) * QM_eff
    stack_pool_bytes = float(n_stacks) * QM_eff
    ext_grids_b = 64.0 * n_r if use_forces_outside else 0.0

    # Persistent device pools: fields (q, mu, ng_zeta)/P and stored/occupied orbitals.
    real_fields = 0.5 if (real < 1.0 and int(d.ns) == 1) else 1.0
    fields_dev = C16 * real_fields * float(d.nq) * mu * float(ng_z) / float(p_ranks)

    n_occ_raw = (
        max(1, int(d.n_occ))
        if (getattr(d, "n_occ", None) is not None and int(d.n_occ) > 0)
        else max(1, min(int(d.nb_qp), int(d.nb)))
    )
    n_occ_pad = _pad(n_occ_raw, p_ranks)
    nb_rows_b = C16 * float(d.nk) * float(nb_g) * float(d.ns) * float(d.ng) / float(p_ranks)
    nb_pts_b = C16 * float(d.nk) * float(nb_face) * float(d.ns) * mu / float(p_ranks)
    occ_rows_b = C16 * float(d.nk) * float(n_occ_pad) * float(d.ns) * float(d.ng) / float(p_ranks)
    occ_psi_grid_b = C16 * float(d.nk) * float(n_occ_pad) * float(d.ns) * n_r / float(p_ranks)
    split_mult = 2.0 if (real < 1.0 and int(d.ns) == 1) else 1.0
    orbitals_dev = (
        split_mult * (nb_rows_b + occ_rows_b)
        + 2.0 * nb_pts_b
        + occ_rows_b
    )

    eff_budget = float(budget_bytes) if float(budget_bytes) > 0.0 else float(32 << 30)
    avail_hbm = max(0.0, eff_budget - max(0.0, float(resident_bytes)))
    route_dtype = "float64" if real < 1.0 else "complex128"
    force_dist = (
        str(linalg or "auto").strip().lower() == "distributed"
        or bool(memory.force_distributed_la())
    )
    q_width = (
        1 if force_dist
        else int(choose_q_batch_width(
            int(d.nq), int(u["mu"]), p_ranks, 0.8 * eff_budget,
            matrices_per_q=MATRICES_PER_Q, dtype=route_dtype,
        ))
    )
    group_m = float(q_width) * M_eff

    # Stack residency matches gw.forces.preparation.Stack & Preparation.roomy:
    # stacks remain on device only while remaining room > max(FORCES_FREE * budget, FORCES_RESERVE * group_m);
    # otherwise they spill to host (and disk beyond 0.75 * host_budget_bytes), and
    # Preparation.fields_aside parks fields_dev on host during forces.matrices.
    roomy_floor = max(FORCES_FREE * eff_budget, FORCES_RESERVE * group_m)
    atoms_kept = 8.0 * n_r * float(FORCES_ATOMS) / float(p_ranks)   # wait on the host with the fields
    persist_base = max(0.0, float(resident_bytes)) + fields_dev + orbitals_dev + QM_eff + atoms_kept + ext_grids_b
    if for_min_p or float(budget_bytes) <= 0.0:
        stacks_dev = 0.0
        fields_aside = not is_cpu
    else:
        dev_stack_cap = max(0.0, eff_budget - persist_base - roomy_floor)
        stacks_dev = min(stack_pool_bytes, dev_stack_cap)
        fields_aside = (not is_cpu) and ((eff_budget - persist_base - stacks_dev) <= roomy_floor)
    # Non-device Stacks (Host/Disk) mirror-half pack Hermitian faces on square meshes (px == py, B >= 2).
    spilled_stacks_raw = herm_factor * max(0.0, stack_pool_bytes - stacks_dev)
    fields_aside_host = fields_dev if fields_aside else 0.0
    # The atoms' arrays, and the matrices of every frequency (also Hermitian-packed Stacks) until settled.
    others_aside_host = (
        atoms_kept + herm_factor * (2.0 if carriers else 1.0) * float(n_nu_eff) * QM_eff
    ) if fields_aside else 0.0
    fields_in_matrices_dev = 0.0 if fields_aside else fields_dev

    finite_host = (
        (not is_cpu)
        and host_budget_bytes is not None
        and math.isfinite(float(host_budget_bytes))
        and float(host_budget_bytes) > 0.0
    )
    h_cap_75 = BAND_TAIL_HOST_CAP_FRAC * float(host_budget_bytes) if finite_host else None
    if h_cap_75 is not None and spilled_stacks_raw > h_cap_75:
        stacks_host_live = h_cap_75
        stacks_disk_per_rank = spilled_stacks_raw - h_cap_75
    else:
        stacks_host_live = spilled_stacks_raw
        stacks_disk_per_rank = 0.0
    host_bytes = stacks_host_live + moments_host + fields_aside_host + others_aside_host
    disk_bytes_total = stacks_disk_per_rank * float(p_ranks)

    # 1. forces.orbitals: build_crystal (bounded orbital tables + sharded G-tables/atoms) + _fields.
    spatial_sym = _band_tail_need_spatial_sym(d)
    atoms_sharded = 8.0 * n_r * float(BAND_TAIL_BASES) / float(p_ranks)
    theta_g_bytes = 8.0 * n_2zeta * float(BAND_TAIL_TABLES * n_sets) / float(p_ranks)
    acc_cap = float(static_cap_bytes(
        BAND_TAIL_SLAB_FRAC, floor=BAND_TAIL_SLAB_FLOOR, ceil=BAND_TAIL_SLAB_CEIL,
        budget_bytes=eff_budget,
    ))
    plane_slab_cap = float(static_cap_bytes(
        BAND_TAIL_SLAB_FRAC, floor=BAND_TAIL_SLAB_FLOOR, ceil=BAND_TAIL_PLANE_SLAB_CEIL,
        budget_bytes=eff_budget,
    ))
    slab_cap = (
        min(plane_slab_cap, float(tile_bytes))
        if (0.0 < float(tile_bytes) < float(1 << 30))
        else plane_slab_cap
    )
    slab_tile = min(8.0 * n_r * float(BAND_TAIL_TABLES), slab_cap)
    orbital_tables_rbox = _orbital_tables_rbox_bytes(n_sets, n_r, acc_cap)
    r_super_cap = float(static_cap_bytes(
        BAND_TAIL_R_SUPER_FRAC, floor=BAND_TAIL_R_SUPER_FLOOR, ceil=BAND_TAIL_R_SUPER_CEIL,
        budget_bytes=eff_budget,
    ))
    if 0.0 < float(tile_bytes) < float(1 << 30):
        r_super_cap = min(r_super_cap, float(tile_bytes))
    n_faces_out = 4 * n_sets + (2 if use_forces_outside else 0)
    untiled_r = C16 * real * mu * ng_z * float(n_faces_out) / float(p_ranks)
    sym_g_ws = min(float(128 << 20), 16.0 * n_2zeta * 18.0) if spatial_sym else 0.0
    s_orb_tables = (
        max(orbital_tables_rbox, theta_g_bytes if spatial_sym else 0.0)
        + theta_g_bytes
        + sym_g_ws
    )
    s_orb_fields = (
        fields_dev + theta_g_bytes + atoms_sharded + (480.0 * n_r if use_forces_outside else 0.0)
        + max(5.0 * M, *_closure_work_bytes(
            face=real * M, fields=C16 * real * mu * ng_z / float(p_ranks), n_sets=n_sets,
            right=min(untiled_r, r_super_cap),
            kept=_kept_tables_bytes(n_sets, n_r, slab_cap, untiled_r / r_super_cap, eff_budget),
            slab=slab_tile, tile=float(tile_bytes), n_faces_out=n_faces_out).values())
    )
    s_orbitals = max(s_orb_tables, s_orb_fields)

    # 2. forces.matrices: _screen (tail_stage, frequency_stage, near_axis_stage, closing_stage).
    mat_base = orbitals_dev + QM_eff + stacks_dev + fields_in_matrices_dev + ext_grids_b
    mat_work = (35.0 if carriers else 30.0) * group_m
    held_per_sample = 2.0 if carriers else 1.0
    if for_min_p:
        mat_block = held_per_sample * group_m
    else:
        room_mat = max(0.0, avail_hbm - mat_base - mat_work)
        mat_block = min(
            0.20 * eff_budget,
            float(n_nu_eff) * held_per_sample * group_m,
            max(held_per_sample * group_m, room_mat),
        )
    s_matrices = mat_base + mat_work + mat_block

    # 3. forces.bands: StoredBands.act + Backward accumulators.  The sums, the results of one block of terms (four weights,
    # half as large if real), and the one of these that is complex again on its way into the sums.
    sets = 4.0 if split_mult > 1.0 else 5.0
    backward_acc = (
        C16 * float(d.nk) * (float(nb_face * nb_face) + float(n_occ_pad * n_occ_pad)) / float(p_ranks)
        + sets * (nb_rows_b + occ_rows_b) + occ_rows_b
    )
    per_pt_fields = C16 * real_fields * float(d.nq) * float(ng_z)
    per_pt_others = C16 * 4.0 * float(d.nk) * float(d.ns * d.ns) * float(d.ng)
    per_rank_mu = max(1.0, mu / float(p_ranks))
    act_min = per_pt_fields + per_pt_others
    if for_min_p:
        act_ws = act_min
    else:
        act_ws = max(
            act_min,
            min(per_rank_mu * (per_pt_fields + per_pt_others), 0.20 * eff_budget)
            + min(per_rank_mu * per_pt_fields, 0.10 * eff_budget),
        )
    s_bands = (fields_dev + orbitals_dev + QM_eff + stacks_dev + backward_acc + 2.0 * QM_eff + act_ws
               + ext_grids_b + (0.0 if fields_aside else atoms_kept))

    # 4. forces.closure: rows of some fields times the matrices, the atoms between the points of their spheres and their
    # bases (3 powers), the table and the orbital functions, in shares of the room that is left; and MeanField CG, which
    # has the occupied orbitals on the grid.
    closure_base = fields_dev + orbitals_dev + QM_eff + stacks_dev + atoms_kept + ext_grids_b
    closure_room = min(eff_budget, max(0.0, avail_hbm - closure_base) / FORCES_CLOSURE_FREE)
    turned_b = 1.25 * min(4.0 * fields_dev, float(static_cap_bytes(
        BAND_TAIL_TURNED_FRAC, ceil=BAND_TAIL_TURNED_CEIL, budget_bytes=eff_budget)))
    closure_table = 8.0 * float(BAND_TAIL_RBOX_TABLES) * n_r
    ext_acc_g = (
        float(BAND_TAIL_ACC_FIELDS) * 8.0 * n_2zeta / float(p_ranks) + 4.0 * M_eff
        if use_forces_outside else 0.0
    )
    orb_diff_1 = 16.0 * 20.0 * 16.0 * float(d.ns) * n_r
    if for_min_p:
        s_closure_eval = closure_base + closure_table + ext_acc_g + max(turned_b, orb_diff_1)
    else:
        orb_diff_b = min(float(max(1, n_occ_pad // p_ranks)) * orb_diff_1, max(orb_diff_1, 0.25 * eff_budget))
        pass_b = min(3.0 * 8.0 * n_r * float(FORCES_BASES) / float(p_ranks),
                     FORCES_PASS_FRAC * max(0.0, avail_hbm - closure_base))
        s_closure_eval = (closure_base + closure_table + ext_acc_g + pass_b
                          + max(turned_b + 1.4 * pass_b, FORCES_ATOMS_FRAC * closure_room, orb_diff_b))
    s_meanfield = (
        fields_dev + orbitals_dev + QM_eff + stacks_dev + ext_grids_b + 4.0 * occ_rows_b
        + (0.5 if split_mult > 1.0 else 1.0) * occ_psi_grid_b
    )
    s_closure = max(s_closure_eval, s_meanfield)

    substages = {
        "forces.orbitals": float(s_orbitals),
        "forces.matrices": float(s_matrices),
        "forces.bands": float(s_bands),
        "forces.closure": float(s_closure),
    }
    peak_substage = max(substages, key=substages.get)
    hbm_bytes = substages[peak_substage]
    if peak_substage == "forces.orbitals":
        bottleneck = (
            "forces.orbitals (orbital tables bounded tile)"
            if s_orb_tables >= s_orb_fields
            else "forces.orbitals (fields + closure)"
        )
        scaling = "O(N_r/P)"
    elif peak_substage == "forces.matrices":
        bottleneck = f"forces.matrices ({n_stacks}*QM_eff pool, w={q_width})"
        scaling = "O(1/P)"
    elif peak_substage == "forces.bands":
        bottleneck = "forces.bands (fields + orbitals + act)"
        scaling = "O(1/P)"
    else:
        bottleneck = (
            "forces.closure (meanfield CG + _z)"
            if s_meanfield > s_closure_eval
            else "forces.closure (half + orb diff)"
        )
        scaling = "O(N_r)"

    f_route = "local-batch" if q_width > 1 else "distributed-face"
    elem_b = 8.0 if real < 1.0 else 16.0
    mat_mult = 35.0 if carriers else 30.0
    f_route_ws = (
        (mat_mult * float(q_width) / float(p_ranks) + 2.0) * mu * mu * elem_b
        if q_width > 1
        else mat_mult * M_eff
    )
    return dict(
        hbm_bytes=float(hbm_bytes),
        orbitals_hbm_bytes=float(s_orbitals),
        matrices_hbm_bytes=float(s_matrices),
        bands_hbm_bytes=float(s_bands),
        closure_hbm_bytes=float(s_closure),
        substages=substages,
        fields_dev_bytes=float(fields_dev),
        orbitals_dev_bytes=float(orbitals_dev),
        stack_pool_bytes=float(stack_pool_bytes),
        stacks_dev_bytes=float(stacks_dev),
        spilled_stacks_host_bytes=float(stacks_host_live),
        moments_host_bytes=float(moments_host),
        fields_aside_host_bytes=float(fields_aside_host),
        others_aside_host_bytes=float(others_aside_host),
        host_bytes=float(host_bytes),
        disk_bytes=float(disk_bytes_total),
        n_stacks=int(n_stacks),
        n_tau=int(n_tau_eff),
        n_line=int(n_line_eff),
        n_nu=int(n_nu_eff),
        bottleneck=bottleneck,
        peak_substage=peak_substage,
        scaling=scaling,
        q_per_group=int(q_width),
        route=f_route,
        route_workspace_bytes=float(f_route_ws),
    )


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
               platform: str = "CUDA",
               n_out: int = 1,
               direct_stream: bool = False,
               q_store: bool = False,
               greens: int = 2) -> dict:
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
    from ffi.fft import chi_kconv_scratch_bytes
    from gw.subtile_stream import select_finest_subtile_grid, select_subtile_2d_grid
    from runtime.tiles import TILE_BYTES
    u = _units(d, P, mesh_shape=mesh_shape)
    px, py = _mesh_shape(P, mesh_shape)
    lim = default_budget_for_platform(platform, "local", ranks=P) if budget is None else float(budget)
    tile = float(TILE_BYTES) if tile_bytes is None else float(tile_bytes)
    mu, nb = u["mu"], u["nb"]
    mu_loc = max(1, mu // px)
    nu = max(1, mu // py)
    n_out_i = max(1, int(n_out))
    direct_s = bool(direct_stream)
    q_store_b = bool(q_store)
    greens_i = int(greens)
    n_kconv = 1 if (direct_s or q_store_b) else n_out_i
    q_eff = int(d.nq) if q_store_b else int(d.nk)

    def _row_bytes(nu_val: int) -> float:
        return C16 * (
            greens_i * d.n_parent * d.ns * d.ns * nu_val
            + 2 * n_kconv * q_eff * nu_val
            + d.n_parent * d.ns * nb
        )

    def _chi0_scratch_for(r_rows: int, s_nu: int) -> float:
        pairs = max(1, int(r_rows) * int(s_nu))
        tile_b = int(C16 * d.n_parent * d.ns * d.ns * pairs)
        return float(chi_kconv_scratch_bytes(
            d.kgrid, d.ns, tile_b, platform=(platform or "CUDA"), optin=OPTIN_SMEM,
            pairs=pairs, n_parent=int(d.n_parent), q_store=q_store_b,
        ))

    residents = u["F"] if v_on_host else (u["QM"] + u["F"])
    banks = (px + py) * u["F1"]
    room = max(0.0, lim - residents)
    headroom_target = max(0.0, 0.84 * lim - residents)
    tiny_1x1_cap = min(0.05 * lim, 0.25 * room)
    gate_1x1 = min(0.90 * room, max(headroom_target, tiny_1x1_cap))
    win_tile = float(min(int(tile), max(64 << 20, int(0.25 * room))))

    chunk_cap: int | None = None
    if direct_s:
        if room <= 0.0:
            chunk_cap = int(TILE_BYTES)
        else:
            raw_cap = min(float(TILE_BYTES), 0.25 * room)
            chunk_cap = int(memory.snap_pow2_bucket(raw_cap, floor=64 << 20, ceil=int(TILE_BYTES)))

    def _direct_chunk_buf(s_nu: int, r_val: int) -> float:
        if not direct_s:
            return 0.0
        import minimax as _minimax
        from runtime.tiles import tile_units as _tile_units
        cb = 2 * 16 * int(d.nq) * int(r_val) * int(s_nu)
        ch = max(1, int(_tile_units(cb, int(_minimax.RESPONSE_NODE_CAPACITY), cap_bytes=chunk_cap)))
        return float(ch * cb)

    # w_isdf._get_chi_minimax_kernel_fused row_bytes: two parent Greens (GN-PPM's real τ), one
    # output's χ_R and its transform, and the window's ψ row.
    row = _row_bytes(nu)
    r_1x1 = max(1, min(mu_loc, int(tile // max(row, 1.0))))
    window = float(r_1x1) * row
    scr_1x1 = _chi0_scratch_for(r_1x1, nu)
    chunk_1x1 = _direct_chunk_buf(nu, r_1x1)
    acc0 = float(n_out_i) * u["QM"]
    acc_1x1 = (
        2.0 * acc0 if (v_on_host and not direct_s and n_out_i >= 2) else acc0
    )
    d2h_1x1 = (
        (min(float(64 << 20), acc0) if direct_s else min(float(256 << 20), acc0))
        if v_on_host
        else 0.0
    )
    consumer = acc_1x1 + d2h_1x1 + window + chunk_1x1 + scr_1x1
    if banks + consumer <= gate_1x1:
        return dict(layout="axis", residents=residents, xla=banks + consumer,
                    banks=banks, acc0=acc_1x1, d2h_strip=d2h_1x1, window=window, scratch=scr_1x1,
                    source=f"axis banks (px+py) F1 + chi0 [nq, mu, mu] + one {window / GB:.2f} GB "
                           "row window")
    from lxkit import leg_for_platform
    is_cpu = not bool(leg_for_platform(platform or "CUDA").accelerator)
    if not is_cpu:
        # Wave 27C/27D: 2D (mu_b, nu_c) sub-tile "axis" shrinks psi banks by (1/N_mu, 1/N_nu);
        # when v_on_host=True, acc0 also streams directly into QHostSpill (shrinking acc0 by
        # 1/(N_mu*N_nu)), whereas resident screening keeps acc0 resident on GPU.
        _last_terms: dict[tuple[int, int], tuple[float, float, float, float, float, float]] = {}

        def _need_chi_sub(s_mu: int, s_nu: int) -> float:
            psi_sub = C16 * d.n_parent * d.ns * nb * (s_mu + s_nu)
            acc_raw = C16 * float(n_out_i) * float(d.nq) * float(s_mu) * float(s_nu)
            acc_sub = (
                (2.0 * acc_raw if (not direct_s and n_out_i >= 2) else acc_raw)
                if v_on_host
                else (acc0 + acc_raw)
            )
            d2h_strip = (
                (min(float(64 << 20), acc_raw) if direct_s else min(float(256 << 20), acc_raw))
                if v_on_host
                else 0.0
            )
            row_sub = _row_bytes(s_nu)
            r_sub = max(1, min(s_mu, int(win_tile // max(row_sub, 1.0))))
            win_sub = float(r_sub) * row_sub
            chunk_sub = _direct_chunk_buf(s_nu, r_sub)
            scr_sub = _chi0_scratch_for(r_sub, s_nu)
            _last_terms[(s_mu, s_nu)] = (psi_sub, acc_sub, d2h_strip, win_sub, chunk_sub, scr_sub)
            return psi_sub + acc_sub + d2h_strip + win_sub + chunk_sub + scr_sub

        sel = select_subtile_2d_grid(
            mu_loc, nu, need_bytes_fn=_need_chi_sub, room_bytes=room, safety=0.90,
            headroom_target_bytes=headroom_target, max_slabs=32, ns=d.ns,
        )
        if sel is None and v_on_host:
            sel = select_finest_subtile_grid(
                mu_loc, nu, max_slabs=32, ns=d.ns,
            )
        if sel is not None:
            n_mu, n_nu, s_mu, s_nu = sel
            if (s_mu, s_nu) not in _last_terms:
                _need_chi_sub(s_mu, s_nu)
            psi_sub, acc_sub, d2h_strip, win_sub, chunk_sub, scr_sub = _last_terms[(s_mu, s_nu)]
            spill_tag = ", host-spill" if v_on_host else ", resident acc0"
            return dict(
                layout="axis", subtile_2d=(n_mu, n_nu),
                residents=residents, xla=psi_sub + acc_sub + d2h_strip + win_sub + chunk_sub + scr_sub,
                banks=psi_sub, acc0=acc_sub, d2h_strip=d2h_strip, window=win_sub, scratch=scr_sub,
                source=(f"axis {n_mu}x{n_nu} sub-tiles (S={s_mu}x{s_nu}{spill_tag}) "
                        f"+ one {win_sub / GB:.2f} GB row window"),
            )
    if residents + banks + consumer <= lim:
        return dict(layout="axis", residents=residents, xla=banks + consumer,
                    banks=banks, acc0=acc_1x1, d2h_strip=d2h_1x1, window=window, scratch=scr_1x1,
                    source=f"axis banks (px+py) F1 + chi0 [nq, mu, mu] + one {window / GB:.2f} GB "
                           "row window")
    return dict(layout="face", residents=residents, xla=consumer,
                banks=0.0, acc0=acc_1x1, d2h_strip=d2h_1x1, window=window, scratch=scr_1x1,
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
                z_plan_override=None,
                linalg: str = "auto") -> tuple[float, bool]:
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
    from distrib_la import supports_donated_distributed_la
    from gw.gflat_memory_model import should_promote_host_to_host_passes
    from lxkit import leg_for_platform

    u = _units(d, P, mesh_shape=mesh_shape)
    leg = leg_for_platform(platform or "CUDA")
    is_cpu = not bool(leg.accelerator)
    has_donated = supports_donated_distributed_la(leg, "eigh")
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
                    0.0 if (P <= 1 or not has_donated)
                    else _platform_contexts(platform, ranks=P)[0]
                )
            else:
                ctx1_eff = float(ctx1_pending)
            px_v, py_v = _mesh_shape(P, mesh_shape)
            tiles_mesh_v = (u["mu"] % px_v == 0 and u["mu"] % py_v == 0)
            if should_promote_host_to_host_passes(
                z,
                n_q_selected=d.nq,
                is_cpu=is_cpu,
                is_cuda=has_donated,
                psi_face_bytes=u["F"],
                m_bytes=u["M"],
                budget_bytes=lim_z,
                tier_pin=tier_pin,
                ctx1_pending=ctx1_eff,
                ranks=int(P),
                linalg=linalg,
                tiles_mesh=tiles_mesh_v,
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


def _sigma_platform_spec(d: Deck, P: int, *, static: bool, platform: str = "CUDA",
                         mesh_shape: tuple[int, int] | None = None,
                         nb_override: int | None = None):
    """Shared analytical Sigma sizes, orbit cuts, and kconv scratch builder for ``d`` at ``P``."""
    from ffi.fft import (
        has_fused_w_parent,
        sigma_kconv_scratch_bytes,
        sigma_kconv_stores_rows_in_kernel,
    )
    from lxkit import leg_for_platform
    px, py = _mesh_shape(P, mesh_shape)
    u = _units(d, P, mesh_shape=mesh_shape)
    plat_in = platform or "CUDA"
    leg = leg_for_platform(plat_in)
    plat_u = leg.key.upper()
    fused_w = has_fused_w_parent(None, d.kgrid, d.ns, platform=plat_in)
    stores_rows_in_kernel = sigma_kconv_stores_rows_in_kernel(
        d.kgrid, d.ns, platform=plat_in, fused_w=fused_w,
    )
    face_div = math.lcm(px, py)
    nb_qp_pad = _pad(max(1, d.nb_qp), face_div)
    nb_eff = (
        int(nb_override) if nb_override is not None
        else (min(u["nb_face"], nb_qp_pad) if static else u["nb_face"])
    )
    sizes = dict(
        nk=d.nk, n_parent=d.n_parent, n_w=d.nq, nb=nb_eff, nb_sig=nb_qp_pad,
        n_rmu=u["mu"], ns=d.ns, px=px, py=py, partner=int(d.trs and not static), static=bool(static),
    )
    mu_loc = max(1, u["mu"] // px)
    g = max(1, -(-mu_loc // 256))
    cuts_fn = lambda: range(g, mu_loc, g)

    def scratch_for(nu_val: int):
        return lambda rows: sigma_kconv_scratch_bytes(
            d.kgrid, d.ns, int(rows) * int(nu_val),
            platform=plat_in, optin=OPTIN_SMEM, fused_w=fused_w,
        )

    return plat_u, u, sizes, fused_w, stores_rows_in_kernel, cuts_fn, scratch_for


def _sigma_new(d: Deck, P: int, *, static: bool, sum_layout: str = "face",
               platform: str = "CUDA",
               mesh_shape: tuple[int, int] | None = None) -> float:
    """The Σ node's new bytes (``ppm_tau_kernel.sigma_pass_bytes``), every local row a cut."""
    from gw.ppm_tau_kernel import sigma_pass_bytes, sigma_row_plan
    from lxkit import leg_for_platform
    plat_u, u, sizes, fused_w, stores_rows_in_kernel, cuts_fn, scratch_for = _sigma_platform_spec(
        d, P, static=static, platform=platform, mesh_shape=mesh_shape)
    R, windows = sigma_row_plan(**sizes, cuts=cuts_fn, fused_w=fused_w)
    price = sigma_pass_bytes(
        **sizes, R=R, passes=len(windows), sum_layout=sum_layout,
        stores_rows_in_kernel=stores_rows_in_kernel, fused_w=fused_w,
        conj_on_load=bool(leg_for_platform(plat_u).accelerator),
        scratch=scratch_for(u["mu"] // sizes["py"]))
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
    is_tangential_synth: bool = False,
) -> dict | None:
    """Analytical 2D ``(N_mu, N_nu)`` sub-tile ``"axis"`` Sigma route via :func:`gw.ppm_tau_kernel.choose_sigma_subtile_plan`.

    Delegates candidate search (including ``r_est = min(int(r_est), int(s_mu))``
    height clamping) to the canonical Sigma sub-tile planner.
    """
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan

    plat_u, _, sizes, fused_w, stores_rows_in_kernel, cuts_fn, scratch_for = _sigma_platform_spec(
        d, P, static=static, platform=platform, mesh_shape=mesh_shape, nb_override=nb_override)
    return choose_sigma_subtile_plan(
        analytical=True,
        sizes=sizes,
        kgrid=d.kgrid,
        platform=plat_u,
        base_no_poles=base_no_poles,
        pole_store=pole_store,
        budget_bytes=budget,
        static=bool(static),
        is_tangential_synth=bool(is_tangential_synth),
        fused_w=fused_w,
        stores_rows_in_kernel=stores_rows_in_kernel,
        scratch_for=scratch_for,
        cuts_fn=cuts_fn,
        tangential_row_w_extra_col=row_w_extra_col,
        tangential_row_w_extra_const=row_w_extra_const,
    )


@lru_cache(maxsize=4096)
def zeta_plan(d: Deck, P: int, *, budget: float | None = None,
              platform: str = "CUDA", host_budget: float | None = None,
              mesh_shape: tuple[int, int] | None = None,
              force_source: str | None = None):
    """The charge μ-batch fit's :class:`gw.gflat_memory_model.MuBatchPlan`, C on the face."""
    from types import SimpleNamespace
    from gw.gflat_memory_model import plan_zeta_route_g
    from lxkit import leg_for_platform
    u = _units(d, P, mesh_shape=mesh_shape)
    lim = default_budget_for_platform(platform, "local", ranks=P) if budget is None else float(budget)
    leg = leg_for_platform(platform or "CUDA")
    is_cpu = not bool(leg.accelerator)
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
                              backend=("cpu" if is_cpu else leg.key.lower()),
                              force_source=force_source)
    return z


class _quiet:
    """The planners' banners and warnings off without disturbing a live run's memory state."""

    def __enter__(self):
        import logging
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore")
        self._log_level = memory._LOG.level
        memory._LOG.setLevel(max(int(self._log_level), logging.ERROR))
        self._sink = memory._HOOK.get("sink")
        self._saved = (
            dict(memory._PENDING),
            dict(memory._ROUTES),
            dict(memory._PLANNED),
            dict(memory._DOOMED),
            dict(memory._WARNED),
            list(memory._FINDINGS),
            set(memory._ROOM_CAP_ZERO_WARNED),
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
        memory._ROOM_CAP_ZERO_WARNED.clear()
        memory._ROOM_CAP_ZERO_WARNED.update(self._saved[6])
        memory._LOG.setLevel(self._log_level)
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
    lim = float(budget) if budget is not None else default_budget_for_platform(platform, str(linalg), ranks=int(P))
    for name, routes in _stage_prices(d, int(P), budget=budget, platform=str(platform),
                                      linalg=str(linalg)):
        rows = [(r, p.bytes(), lim) for r, p in routes]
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
