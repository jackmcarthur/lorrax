"""The route-G ζ-fit planner and the centroid-load tile rule.

Every ζ channel (charge and the three current channels) runs route G:
``Z_q(μ, G)`` formed a batch of centroids at a time, the whole-tile factor
applied on each G tile.  :func:`plan_zeta_route_g` sizes the batch from the
device budget beside the resident raw-parent ψ carrier and places the Z store;
docs/architecture/zeta_fit_mubatch.md owns the algorithm and its byte table,
docs/architecture/memory-model.md the per-rank inventory.
:func:`centroid_fft_tile_geometry` bounds the k tile of a centroid ψ load,
which the artifact-reuse loaders use without planning a fit.
"""
from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math
from typing import Optional

from common.log import block, get_logger, record
from gw import comm_model
from runtime.padding import padded_axis
from runtime.tiles import TILE_BYTES, tile_units

log = get_logger(__name__)


_C128 = 16  # bytes per complex128


def _c128(*dims, shard: int = 1) -> float:
    """Per-rank complex128 bytes for ``dims`` sharded over ``shard`` ranks."""
    n = 1
    for d in dims:
        n *= int(d)
    return _C128 * n / max(int(shard), 1)


def _local_device_count(mesh_xy) -> int:
    """Number of local devices owned by this process on ``mesh_xy`` (1 when unspecified)."""
    ld = getattr(mesh_xy, "local_devices", None)
    return max(1, len(ld)) if ld else 1


def _even_g_tile(per_g: float, n_g: int, align: int, target: float) -> int:
    """G columns per tile at ``per_g`` bytes each: a fifth of the budget or 8 tiles of memory at
    most, a multiple of ``align``, and no sliver at the end."""
    cap = min(0.20 * target, 8.0 * float(TILE_BYTES))
    widest = min(int(max(align, (cap // max(per_g, 1.0)) // align * align)),
                 math.ceil(n_g / align) * align)
    n_tiles = math.ceil(n_g / widest)
    return math.ceil(math.ceil(n_g / n_tiles) / align) * align


def zeta_g_tile(n_q: int, mu: int, n_g: int, mesh_xy) -> int:
    """The G tile of a V pass over a finished ζ: :func:`plan_zeta_route_g`'s rule for the faces."""
    from common.gpu_utils import device_budget_bytes
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    per_g = 3.0 * _c128(n_q, mu, 1, shard=px * py) + 4.0 * _c128(1, mu, 1, shard=px)
    return _even_g_tile(per_g, int(n_g), py, float(device_budget_bytes()))


def zstore_layout(q_count, mu_slots, g_carrier, *, n_vertex, n_ranks,
                  host_budget_bytes, n_local_devices: int = 1):
    """Return complex128 store bytes per rank and its host/disk placement.

    ``mu_slots`` includes every allocated batch slot, and ``g_carrier``
    includes the G-tile padding.  ``host_budget_bytes`` is per-device when
    ``n_local_devices == 1`` (default) or per-process when ``n_local_devices``
    gives the process's local device count.
    """
    store = n_vertex * _c128(q_count, mu_slots, g_carrier, shard=n_ranks)
    n_loc = max(1, int(n_local_devices))
    return float(store), 'host' if (store * n_loc) <= host_budget_bytes else 'disk'


def centroid_fft_tile_geometry(
    *, nk: int, band_chunk: int, p_band: int,
) -> tuple[int, int]:
    """Return ``(k_tile, local_flat_rows)`` for a centroid WFN transfer.

    The loader mesh-rounds its global band tile before distributing that
    axis.  Bound ``k_tile * (band_tile / p_band)`` by that same physical band
    tile, so the local FFT-row batch does not grow just because the band axis
    is divided over more ranks.  This pure rule also serves artifact-reuse
    paths, which need a safe centroid resample but deliberately do not run the
    full zeta-fit memory planner.
    """
    nk = int(nk)
    band_chunk = int(band_chunk)
    p_band = int(p_band)
    if nk <= 0 or band_chunk <= 0 or p_band <= 0:
        raise ValueError(
            "centroid FFT geometry requires positive nk, band_chunk, and "
            f"p_band; got nk={nk}, band_chunk={band_chunk}, p_band={p_band}")
    from runtime.padding import padded_axis
    band_tile = padded_axis(
        band_chunk, p_band, name="centroid FFT band tile").carrier
    local_bands = band_tile // p_band
    k_tile = min(nk, max(1, band_tile // local_bands))
    return k_tile, k_tile * local_bands


def loader_band_chunk(*, nb: int, nk: int, ns: int, ngkmax: int, n_rmu: int,
                      mesh_xy, p_band: int, floor: int) -> int:
    """The ψ loader's band tile off the ζ-fit plan (ζ reuse, current faces), from the run budget.

    Per band of the tile, per rank: the streamed G-flat rows and the tile's
    centroid samples, ``(k_tile/p_band)·ns·16·(ngkmax + n_rmu)``, and its X/Y
    faces ``k_tile·ns·16·(μ_x + μ_y)``, with ``k_tile`` from
    :func:`centroid_fft_tile_geometry`.  The tile count is the fewest whose
    tile fits the fixed tile (``runtime.tiles``); the tile is ``nb`` over that
    count, rounded up to ``p_band`` (least band padding), and never below
    ``floor`` (the automatic chunk, ``gw_config.AUTOMATIC_BAND_CHUNK_SIZE``).
    """
    from runtime.tiles import tile_units
    nb, p_band = int(nb), int(p_band)
    k_tile, _ = centroid_fft_tile_geometry(nk=int(nk), band_chunk=max(int(floor), 1),
                                           p_band=p_band)
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    mu_x, mu_y = -(-int(n_rmu) // px), -(-int(n_rmu) // py)
    per_band = (k_tile / p_band * int(ns) * 16.0 * (int(ngkmax) + int(n_rmu))
                + k_tile * int(ns) * 16.0 * (mu_x + mu_y))
    fit = tile_units(per_band, nb)
    n_tiles = -(-nb // max(fit, 1))
    tile = padded_axis(-(-nb // n_tiles), p_band, name="psi loader band tile").carrier
    floor_pad = padded_axis(max(1, int(floor)), p_band, name="psi loader band floor").carrier
    nb_pad = padded_axis(nb, p_band, name="psi loader band extent").carrier
    return int(min(max(tile, floor_pad), nb_pad))


# ---------------------------------------------------------------------------
# The μ-batch ζ fit (docs/architecture/zeta_fit_mubatch.md)
# ---------------------------------------------------------------------------

#: Host RAM a Z store may claim, as a fraction of the node's live MemAvailable
#: (``common.gpu_utils.host_bytes_per_process``), measured at plan time, after
#: the ψ read's staging is released.
_ZSTORE_HOST_FRAC = 0.8
#: Per-rank retained read staging budget in ``phdf5/context.cc`` (``kReadRetainBudget``):
#: cap disk-placed ZStore ``g_tile`` so each 1-q face ``read_tile`` slab stays
#: ``<= 256 MiB/rank``, eliminating repeated ``cudaMallocHost``/``cudaFreeHost`` stalls.
_ZSTORE_DISK_READ_RETAIN_BYTES = 256 << 20
#: Fraction of ``raw_host_budget`` available to sustained host-resident tensors
#: (``B_host`` / Tier-2 ``ψ(G)``) that coexist with ZStore and staging buffers.
_HOST_BUDGET_FRACTION = 0.85
#: Transient ``charge_factor`` handoff cap for Tier-1 ``resident`` + ``B_host``:
#: ``ψ(G)`` returns to GPU before ZStore is allocated, and ``raw_host_budget``
#: already applies ``_ZSTORE_HOST_FRAC = 0.8`` (51.2 GB/rank on Perlmutter, so
#: 80 Ry 20k-band 73k's 46.84 GB transient overlap promotes cleanly to Tier 1).
_HOST_TRANSIENT_FRACTION = 1.0


@dataclasses.dataclass(frozen=True)
class MuBatchPlan:
    """Resolved μ-batch fit plan: every size comes from the one budget."""
    route: str                 # 'cache' (flat r blocks) | 'planes'
    source: str                # 'cache' | 'resident' | 'host' | 'host_passes' | 'device_passes'
    band_chunk: int            # ψ band chunk (cache build / plane regeneration)
    k_chunk: int               # parents regenerated per step (plane route)
    b: int                     # μ batch (multiple of P)
    n_batch: int
    r_sub: int                 # points (cache) or planes (planes) per sub-block
    row_chunk: int             # FFT rows per scan step
    g_tile: int                # G slots per store tile (multiple of P)
    placement: str             # 'host' | 'disk' (never the device)
    hwm_bytes: float
    budget_bytes: float
    target_bytes: float
    breakdown: dict
    transfer: dict
    green_tile_bytes: float = 0.0   # nk·ns²·μ²·16/P: the GW run's unit
    min_config_bytes: float = 0.0   # the smallest configuration's HWM
    collectives_per_batch: int = 0
    min_call_bytes: float = 0.0     # smallest per-rank collective payload
    min_efficient_bytes: float = 0.0  # gw.comm_model.min_efficient_payload (diagnostic)
    store_bytes: float = 0.0        # Z store per rank
    host_budget_bytes: float = 0.0  # host share per rank at plan time
    n_vertex: int = 1               # channels sharing the loop (1 charge, 3 currents)
    # b -> raw parents per stage-0 chunk of a batch of b slots
    p_chunk: object = dataclasses.field(default=None, repr=False, compare=False)
    # (b_src, n_pg, c_out, n_blk) -> the batch's working-set bytes: whole-
    # orbit source rows b_src, owner plane stage c_out rows x n_blk blocks
    # (route_g_plane_chunk)
    working_set: object = dataclasses.field(default=None, repr=False, compare=False)
    n_planes: int = 0               # planes along the fit axis (n_a)
    min_c: int = 1                  # widest centroid orbit: the smallest owner bin
    c_out: int = 0                  # owner plane stage of the planned batch:
    n_blk: int = 1                  # c_out rows at a time, n_blk plane blocks
    plane_tile_bytes: float = 0.0   # fixed-tile working-set ceiling for row chunking
    psi_host_bytes: float = 0.0     # host-resident ψ(G) per rank (Tier 2 / Tier 3 host_passes)
    n_r_passes: int = 1             # outer right-window passes (1 for Tiers 1-2 or single-pass Z-before-B Tier 3, >=2 when split)
    r_pass_bands: int = 0           # logical bands per right-window slab in Tier 3 (0 for Tiers 1-2)
    b_host_staged: bool = False     # charge B held in QHostSpill across mu-batch -> 1-q V_q handoff
    b_host_bytes: float = 0.0       # live host B_host bytes per rank during mu-batch (0 in Tier 3)
    n_ranks: int = 1                # mesh size P used when constructing the plan

    def format(self) -> str:
        gt = max(self.green_tile_bytes, 1.0)
        tier_str = (
            f"source {self.source}"
            if self.n_r_passes <= 1 else
            f"source {self.source}, {self.n_r_passes} passes x {self.r_pass_bands} bands"
        )
        if self.b_host_staged:
            tier_str += ", B host"
        lines = [
            "  ISDF μ-batch plan (one budget; docs/architecture/zeta_fit_mubatch.md)",
            f"    fit route     = {self.route} ({tier_str}, "
            f"band chunk {self.band_chunk}, k chunk {self.k_chunk})",
            f"    μ batch       = {self.b}  (whole orbits per owner, at least "
            f"{self.min_c} each; {self.n_batch} batches, "
            f"{self.collectives_per_batch} collectives each, smallest "
            f"{self.min_call_bytes / 1e6:.1f} MB/rank (efficient >= "
            f"{self.min_efficient_bytes / 1e6:.1f}))",
            f"    r sub-block   = {self.r_sub} planes per group; owner plane stage "
            f"{self.c_out} rows at a time, {self.n_blk} plane block(s)",
            f"    ζ back-solve  = whole-tile factor on its q owners, applied on each "
            f"G tile",
            f"    channels      = {self.n_vertex} (one k-convolution, accumulator and "
            f"Z store each; every other stage shared)",
            f"    Z store       = {self.placement} ({self.store_bytes / 1e9:.1f} GB/rank; "
            f"host share {self.host_budget_bytes / 1e9:.1f} GB/rank from MemAvailable), "
            f"G-vector tile {self.g_tile}, q-local finalize",
        ]
        if self.psi_host_bytes > 0.0:
            lines.append(
                f"    host ψ(G)     = {self.psi_host_bytes / 1e9:.2f} GB/rank "
                f"({self.source}, {self.n_r_passes} pass(es))"
            )
        if self.b_host_staged:
            lines.append(
                f"    host B factor = {self.b_host_bytes / 1e9:.2f} GB/rank "
                f"(QHostSpill 1-q V_q handoff)"
            )
        lines.extend([
            f"    G_tile unit   = {gt / 1e9:.3f} GB/dev (nk·ns²·μ²·16/P); "
            f"feasibility ceiling 4·G_tile = {4 * gt / 1e9:.2f}",
            f"    minimum cfg   = {self.min_config_bytes / 1e9:.2f} GB/dev "
            f"({self.min_config_bytes / gt:.2f} G_tile, "
            f"{'within' if self.min_config_bytes <= 4 * gt else 'OVER'} the ceiling)",
            f"    target        = {self.target_bytes / 1e9:.2f} GB/dev of "
            f"{self.budget_bytes / 1e9:.2f}",
            f"    HWM estimate  = {self.hwm_bytes / 1e9:.2f} GB/dev "
            f"({self.hwm_bytes / gt:.2f} G_tile)",
            "    terms (GB/dev, G_tile):",
        ])
        for k, v in sorted(self.breakdown.items(), key=lambda kv: -kv[1]):
            lines.append(f"      {k:.<22s} {v / 1e9:>8.3f}  {v / gt:>6.2f}")
        lines.append("    whole-fit volumes (GB/rank): " + ", ".join(
            f"{k} {v / 1e9:.1f}" for k, v in self.transfer.items()))
        return "\n".join(lines)


def should_promote_host_to_host_passes(
    plan: "MuBatchPlan",
    *,
    n_q_selected: int,
    is_cpu: bool,
    is_cuda: bool,
    psi_face_bytes: float,
    m_bytes: float,
    budget_bytes: float,
    tier_pin: str = "auto",
    ctx1_pending: float = 0.0,
    ranks: int | None = None,
    linalg: str | None = None,
    tiles_mesh: bool = True,
) -> bool:
    """Single-source-of-truth Tier-3 ``host -> host_passes`` promotion predicate.

    Shared by ``common.memory_plan`` and ``gw.gw_init`` so planner and runtime
    agree 100% when ``QM > 0.85 * host_budget`` forces ``plan_zeta_route_g``
    to drop ``b_host_staged`` and leave ``C factor`` on GPU in ``source='host'``.
    """
    if is_cpu or int(n_q_selected) <= 1 or str(tier_pin).strip().lower() == "gpu":
        return False
    if plan.source != "host" or bool(getattr(plan, "b_host_staged", False)):
        return False
    if "C factor" not in getattr(plan, "breakdown", {}):
        return False
    if float(plan.hwm_bytes) > float(budget_bytes):
        return True
    from gw.stage_inventory import effective_linalg_resident_peak
    eff_ranks = int(ranks) if ranks is not None else int(getattr(plan, "n_ranks", 1) or 1)
    res_peak = effective_linalg_resident_peak(
        psi_dev_bytes=0.0,
        faces_bytes=float(psi_face_bytes),
        m_bytes=float(m_bytes),
        n_q=int(n_q_selected),
        ranks=eff_ranks,
        is_cuda=bool(is_cuda),
        ctx_bytes=float(ctx1_pending),
        linalg=linalg,
        tiles_mesh=bool(tiles_mesh),
        budget_bytes=float(budget_bytes),
    )
    return res_peak > float(budget_bytes)


def log_mubatch_plan(plan: "MuBatchPlan", *, summary: bool = False,
                     fit: str | None = None) -> None:
    """Log the analytic proposal, or the selected batch/storage summary.

    The DEBUG table is the ``isdf.mubatch_plan`` receipt. The MEMORY MODEL
    summary retains the proposal's analytic HWM, labelled as such; the fit
    books its executable separately. ``fit`` distinguishes charge/current fits.
    """
    if not summary:
        fields = {f.name: getattr(plan, f.name)
                  for f in dataclasses.fields(plan) if f.repr}
        log.debug("Analytic proposal:\n" + plan.format(),
                  extra=record("isdf.mubatch_plan", **fields))
    else:
        n_batch = int(plan.n_batch)
        suffix = f" ({fit})" if fit else ""
        src_note = (
            "" if plan.source == "resident" else
            f", ψ(G) {plan.source}" + (
                f" ({plan.n_r_passes} passes)" if plan.n_r_passes > 1 else ""
            )
        )
        if getattr(plan, "b_host_staged", False):
            src_note += ", B host"
        log.info(f"{n_batch} mu batch{'es' if n_batch != 1 else ''} of {int(plan.b)} "
                 f"centroids, Z store on the {plan.placement} "
                 f"({plan.store_bytes / 1e9:.3f} GB/rank){src_note}; owner planes "
                 f"{plan.c_out} rows x {plan.n_blk} block(s); analytic proposal "
                 f"estimate {plan.hwm_bytes / 1e9:.2f} GB per device",
                 extra=block("memory", label="zeta fit" + suffix))
        psi = next((v for k, v in plan.breakdown.items() if "resident" in k), None)
        if psi:
            log.info(f"{psi / 1e9:.2f} GB per device (conj psi(G) slice)",
                     extra=block("memory", label="resident psi" + suffix))
        if plan.psi_host_bytes > 0.0:
            log.info(f"{plan.psi_host_bytes / 1e9:.2f} GB/rank "
                     f"(host psi(G) stream, {plan.n_r_passes} pass(es))",
                     extra=block("memory", label="host psi" + suffix))


def route_g_load_band_chunk(
    n_p: int, nb: int, ns: int, psi_ngkmax: int, n_ranks: int, *,
    tile_bytes: int = TILE_BYTES,
) -> int:
    """Band-chunk width for :func:`common.psi_G_store.load_parent_psi_G` on route G.

    ``load_parent_psi_G`` holds the band-sharded read ``chunk`` and its
    G-sharded ``g_chunk`` simultaneously per rank (``2 * n_p * wc * ns * Gp * 16``
    bytes).  Setting ``band_chunk = nb`` on large-cell decks (e.g. ``nb = 9092,
    ngk = 250k``) allocates a ``2x psi_G`` spike (~60-72 GB/GPU).  Capping the
    live ``chunk + g_chunk`` pair at ``TILE_BYTES`` (so total staging including
    reduce-scatter stays strictly ``<= 2 * TILE_BYTES``) bounds the transient
    independently of device budget while leaving small decks at ``int(nb)``.
    """
    P_ = max(1, int(n_ranks))
    nb_i = max(1, int(nb))
    Gp = math.ceil(max(1, int(psi_ngkmax)) / P_)
    per_band_staging = 2.0 * _c128(max(1, int(n_p)), 1, max(1, int(ns)), Gp)
    fit = int(float(tile_bytes) // max(per_band_staging, 1.0))
    if fit >= nb_i:
        return nb_i
    if fit >= P_:
        return (fit // P_) * P_
    return min(nb_i, P_)


def _resolve_route_g_platform(backend: str | None, mesh_xy) -> str:
    """Resolve canonical platform ``'CUDA' | 'ROCM' | 'CPU' | 'GPU'`` without conflating ``'gpu'`` with CUDA."""
    from lxkit import normalize_platform
    raw = "" if backend is None else str(backend).strip().lower()
    direct = normalize_platform(backend)
    if direct is not None:
        return direct.upper()
    if mesh_xy is not None and hasattr(mesh_xy, "devices") and hasattr(mesh_xy, "local_devices"):
        try:
            from distrib_la import mesh_platform
            plat = normalize_platform(mesh_platform(mesh_xy))
            if plat is not None:
                plat_u = plat.upper()
                return "GPU" if (raw == "gpu" and plat_u == "CPU") else plat_u
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            log.debug("route-G platform probe via distrib_la.mesh_platform skipped: %s", exc)
    try:
        import jax
        devs = jax.local_devices()
        if devs:
            vend = normalize_platform(device=devs[0])
            if vend is not None:
                vend_u = vend.upper()
                return "GPU" if (raw == "gpu" and vend_u == "CPU") else vend_u
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        log.debug("route-G platform probe via lxkit.normalize_platform skipped: %s", exc)
    return "GPU" if raw == "gpu" else "CPU"


def plan_zeta_route_g(*, meta, mesh_xy, n_q_selected: int, ngkmax: int,
                      psi_ngkmax: int, fit_nb: int, n_col: int, n_s: int,
                      budget_gb: float,
                      psi_face_bytes: float = 0.0, n_vertex: int = 1,
                      n_parent: int | None = None, orbit_width: int = 1,
                      factor_on_face: bool = False,
                      equal_windows: bool = False,
                      fit_nb_left: int | None = None,
                      host_budget_bytes: float | None = None,
                      backend: str | None = None,
                      force_source: str | None = None) -> MuBatchPlan:
    """Size the route-G μ-batch fit with automatic 3-tier ψ(G) streaming.

    Selects among three tiers deterministically from rank-agreed budgets:
      * **Tier 1** (``source='resident'``): ``ψ(G)`` stays on device when the
        minimum resident configuration fits within ``0.85 * target`` and
        ``fits == True`` (bit-for-bit identical to the legacy resident path).
      * **Tier 2** (``source='host'``, GPU only): ``ψ(G)`` resides on host
        NumPy tiles and streams band chunks via :class:`RouteGHostPipeline`
        (``<= 3 * TILE_BYTES / 8`` on GPU) whenever Tier 1 exceeds GPU headroom
        and ``PsiG <= 0.85 * host_budget``.
      * **Tier 3** (``source='host_passes'`` on GPU, ``source='device_passes'`` on CPU):
        executes Z-before-B (freeing ``ψ(G)`` before host ``B`` is allocated) and
        partitions the right band window into ``M >= 1`` disjoint passes (``M = 1``
        when full ``ψ(G)`` fits host RAM alone once ``B`` is deferred, else
        ``M >= 2``) so ``psi_L + psi_R_slab + ZStore`` stays strictly inside
        host/CPU RAM with a single ``WFN.h5`` read.

    On CPU (``backend == 'cpu'``), ``ZStore``'s host budget is capped by
    ``max(0.0, target - hwm_without_store)`` so host-placed ``ZStore`` never
    over-commits shared CPU RAM alongside the active JAX working set.
    """
    from runtime.padding import mesh_divisor
    P_ = int(mesh_divisor(mesh_xy))
    nk, ns = int(meta.nk_tot), int(meta.nspinor)
    n_p = nk if n_parent is None else int(n_parent)
    mu = int(getattr(meta, "n_rmu_padded", None) or meta.n_rmu)
    c_orb = max(1, int(orbit_width))
    b_min = P_ * c_orb
    fft_grid = tuple(int(v) for v in meta.fft_grid)
    n_rtot = int(math.prod(fft_grid))
    n_a = max(fft_grid)
    ps = n_rtot // n_a
    Q, N_G = int(n_q_selected), int(ngkmax)
    Q_pad = math.ceil(Q / P_) * P_
    Q_loc = Q_pad // P_
    Gp = math.ceil(int(psi_ngkmax) / P_)
    nb_logical = max(1, int(fit_nb))
    nb = padded_axis(nb_logical, P_, name="route-G fit bands").carrier
    budget = target = float(budget_gb) * 1e9
    n_v = int(n_vertex)
    n_lr = 1 if equal_windows else 2

    if force_source is not None and force_source not in (
        'resident', 'host', 'host_passes', 'device_passes'
    ):
        raise ValueError(
            f"plan_zeta_route_g: invalid force_source={force_source!r}; "
            "expected 'resident', 'host', 'host_passes', or 'device_passes'")

    plat_u = _resolve_route_g_platform(backend, mesh_xy)
    is_cpu = (plat_u == "CPU")

    if host_budget_bytes is not None:
        raw_host_budget = max(0.0, float(host_budget_bytes))
    else:
        from common.gpu_utils import host_bytes_per_process
        raw_host_budget = (
            float(host_bytes_per_process(_ZSTORE_HOST_FRAC))
            / float(_local_device_count(mesh_xy))
        )

    c_fac_bytes = n_v * (_c128(Q, mu, mu, shard=P_) if factor_on_face else _c128(Q_loc, mu, mu))
    base_no_b_terms = {
        "centroid faces": float(psi_face_bytes),
        "sphere tables": 12.0 * nk * Gp + 4.0 * nk * n_col * n_s + 8.0 * Q * N_G,
    }
    base_no_b = sum(base_no_b_terms.values())
    base_with_b = c_fac_bytes + base_no_b
    psi_bytes = _c128(n_p, nb, ns, Gp)

    r_zeta = (3.0 * N_G / (4.0 * math.pi)) ** (1.0 / 3.0)
    n_zc = min(ps, math.ceil(1.3 * math.pi * r_zeta * r_zeta))
    n_za = min(n_a, math.ceil(2 * r_zeta) + 1)

    def _size_tier(tier_source: str, *, dev_psi_bytes: float, nb_stage0: int,
                   base_total: float = base_with_b):
        streaming_host = tier_source in ('host', 'host_passes')

        def in_flight(n_pc, b_val):
            # Match isdf.zeta_mubatch.route_g_band_chunk_widths and
            # route_g_host_stage0_peak_bytes: one shared nb_cap caps both X_B
            # (<= TILE_BYTES // 8) and psi_c (<= TILE_BYTES // 8 for host
            # streaming so 2 in-flight H2D chunks + conj(psi_c) <= 384 MiB, or
            # <= TILE_BYTES // 4 on resident paths).
            # Direct-DFT ph_b is permanently retired: Tiers 1-2 use band-chunked
            # O(nb_c) face gather (0 extra full-band xb_p_x), while Tier 3 runs
            # SphereBoxPlan 3D IFFT tiled to <= 128 MiB per rank.
            xb_per_band = max(1, _C128 * int(n_pc) * ns * int(b_val))
            psi_per_band = max(1, _C128 * int(n_pc) * ns * max(1, Gp))
            psi_cap = (TILE_BYTES // 8) if streaming_host else (TILE_BYTES // 4)
            nb_cap = max(1, min((TILE_BYTES // 8) // xb_per_band,
                                psi_cap // psi_per_band))
            nb_c = min(int(nb_stage0), nb_cap)
            xb_bytes = _c128(n_pc, nb_c, ns, b_val)
            fft_box_bytes = 0.0
            if tier_source in ('host_passes', 'device_passes'):
                fft_tile_cap = 128 * 2**20
                ws_tile = max(
                    1,
                    min(
                        int(nb_c) * ns,
                        fft_tile_cap // max(1, _C128 * int(n_pc) * n_rtot),
                    ),
                )
                fft_box_bytes = 2.0 * _c128(n_pc, ws_tile, n_rtot)
            if streaming_host:
                psi_chunk_bytes = _c128(n_pc, nb_c, ns, Gp)
                x_c = 3 * xb_bytes + 3.0 * psi_chunk_bytes + fft_box_bytes
            else:
                x_c = 3 * xb_bytes + fft_box_bytes
            d_c = n_lr * _c128(n_pc, ns, b_val, ns, Gp)
            return max(x_c + d_c, 2 * d_c)

        def p_chunk(b_val):
            if (streaming_host
                    and _c128(n_p, nb_stage0, ns, Gp) > float(TILE_BYTES // 8)
                    and n_lr * _c128(1, ns, b_val, ns, Gp) >= max(
                        4.0 * 1024.0 * 1024.0,
                        comm_model.min_efficient_payload(P_ - 1))):
                return 1
            fit_p = tile_units(_c128(1, nb_stage0, ns, b_val), n_p)
            if streaming_host:
                fit_p = min(fit_p, tile_units(_c128(1, 1, ns, Gp), n_p))
            return _balanced(n_p, fit_p)

        def stages(b_val, n_pg, c_out=None, n_blk=1):
            c, r_pl = b_val // P_, n_pg * ps
            co = c if c_out is None else int(c_out)
            n_ap = math.ceil(math.ceil(n_a / n_pg) / int(n_blk)) * n_pg
            rows = {"Z rows (+1 lookahead)": 2 * n_v * _c128(Q, c, N_G)}
            d_g = n_lr * _c128(n_p, ns, b_val, ns, Gp)
            n_pc = p_chunk(b_val)
            return [
                dict(rows, **{"pair projectors (owner)": d_g if n_pc < n_p else 0.0,
                              "parent chunk in flight": in_flight(n_pc, b_val)}),
                dict(rows, **{"pair projectors (owner)": d_g,
                              "D cylinder (plane block)": _c128(nk, n_ap, ns, n_lr * co, ns, n_col)
                              + _c128(ns, n_lr * co, ns, n_col, n_s)}),
                dict(rows, **{"D cylinder (plane block)": _c128(nk, n_ap, ns, n_lr * co, ns, n_col),
                              "pair projectors (owner)": d_g if co < c or n_blk > 1 else 0.0,
                              "plane group": 2 * _c128(nk, n_pg, ns, n_lr * co, ns, ps),
                              "k-conv + Z": 9 * _c128(nk, co, r_pl) + 3 * n_v * _c128(Q, co, r_pl),
                              "ζ cylinder accumulator": n_v * _c128(Q, co, n_zc, n_za)}),
            ]

        def ws(b_val, n_pg, c_out=None, n_blk=1):
            return max(stages(b_val, n_pg, c_out, n_blk), key=lambda d: sum(d.values()))

        avail = max(0.0, target - base_total - dev_psi_bytes)

        def working_set(b_src, n_pg_, c_out, n_blk):
            return base_total + dev_psi_bytes + sum(ws(b_src, n_pg_, c_out, n_blk).values())

        need_min = working_set(b_min, 1, 1, n_a)
        b_top = math.ceil(mu / P_) * P_
        plane = stages(b_min, 1, 1, 1)[2]
        n_pg = _balanced(n_a, tile_units(plane["plane group"] + plane["k-conv + Z"], n_a))
        n_grp = -(-n_a // n_pg)
        base_src_cap = min(0.45 * avail, 24.0 * float(TILE_BYTES))

        def _bisect_b(cap_bytes: float, *, check_plane: bool = False) -> int:
            def _ok(c: int) -> bool:
                if sum(stages(P_ * c, 1, 1, 1)[0].values()) > cap_bytes:
                    return False
                if check_plane and working_set(P_ * c, n_pg, 1, n_grp) > target:
                    return False
                return True

            if not _ok(c_orb):
                return b_min
            lo, hi = c_orb, b_top // P_
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if _ok(mid) else (lo, mid - 1)
            b_pick = P_ * lo
            b_bal = max(b_min, math.ceil(math.ceil(mu / math.ceil(mu / b_pick)) / P_) * P_)
            if check_plane and b_bal > b_min and working_set(b_bal, n_pg, 1, n_grp) > target:
                return b_pick
            return b_bal

        b_val = _bisect_b(base_src_cap, check_plane=False)
        if streaming_host and math.ceil(mu / b_val) > 16:
            # High batch counts on host-streaming paths repeat psi(G) PCIe H2D
            # every batch; unlock up to 0.70 * avail while keeping the owner's
            # plane stage (c_out=1, n_blk=n_grp) strictly within target.
            b_wide = _bisect_b(0.70 * avail, check_plane=True)
            if b_wide > b_val:
                b_val = b_wide
        plane_tile_bytes = base_total + dev_psi_bytes + min(0.45 * avail, 16.0 * float(TILE_BYTES))
        c_out, n_blk, fits = _plane_stage(
            working_set, target, c_plan=b_val // P_, c_src=b_val // P_,
            n_pg=n_pg, n_planes=n_a, n_ranks=P_,
            plane_tile_bytes=plane_tile_bytes)
        n_batch = math.ceil(mu / b_val)
        n_pc = p_chunk(b_val)
        n_ch0 = -(-n_p // n_pc)
        ws_sel = ws(b_val, n_pg, c_out, n_blk)
        hwm_sel = base_total + dev_psi_bytes + sum(ws_sel.values())
        return dict(
            b=b_val, n_batch=n_batch, n_pg=n_pg, c_out=c_out, n_blk=n_blk,
            fits=fits, need_min=need_min, plane_tile_bytes=plane_tile_bytes,
            p_chunk=p_chunk, working_set=working_set, n_pc=n_pc, n_ch0=n_ch0,
            ws=ws_sel, hwm=hwm_sel, dev_psi_bytes=dev_psi_bytes,
        )

    # Resolve left-window logical band count for Tier-3 partitioning.
    if equal_windows:
        nb_l_logical = nb_logical
    elif fit_nb_left is not None:
        nb_l_logical = max(1, min(int(fit_nb_left), nb_logical))
    elif hasattr(meta, "b_id_3") and hasattr(meta, "b_id_0"):
        nb_l_logical = max(1, min(int(meta.b_id_3) - int(meta.b_id_0), nb_logical))
    else:
        nb_l_logical = max(1, min(nb_logical, nb_logical // 4 or 1))
    nb_l_car = padded_axis(nb_l_logical, P_, name="route-G left bands").carrier
    nb_r_extra_logical = max(0, nb_logical - nb_l_logical)
    psi_l_bytes = _c128(n_p, nb_l_car, ns, Gp)
    psi_r_extra_bytes = _c128(n_p, nb_r_extra_logical, ns, Gp)
    staging_reserve = min(float(TILE_BYTES), 0.10 * raw_host_budget)

    # Tier 1 + B_host promotion policy:
    # - Fast path: if Tier 1 fits comfortably with B on device AND V_q won't need 1-q host
    #   staging anyway, stay 100% bit-exact on the legacy resident path (b_host_staged=False).
    # - Otherwise, if keeping charge B in QHostSpill promotes ψ(G) to resident on GPU
    #   (or avoids spilling B twice before 1-q V_q), stage B on host across mu-batch -> V_q.
    vq_will_1q = bool(
        (not is_cpu) and factor_on_face and n_v == 1 and Q > 1
        and ((2.0 * c_fac_bytes + float(psi_face_bytes) + _c128(1, mu, mu, shard=P_)) > target)
    )
    t1_res = _size_tier('resident', dev_psi_bytes=psi_bytes, nb_stage0=nb, base_total=base_with_b)
    t1_res_fits = bool(t1_res['fits'] and (t1_res['need_min'] <= 0.85 * target))
    from common.collectives import should_use_disk_q_spill
    _b_disk_stage = _c128(1, mu, mu, shard=P_) + 0.5e9
    b_can_disk_spill = bool(
        (not is_cpu) and factor_on_face and n_v == 1 and Q > 1
        and (_b_disk_stage <= _HOST_BUDGET_FRACTION * raw_host_budget)
        and should_use_disk_q_spill(
            qm_bytes=c_fac_bytes,
            host_budget_bytes=raw_host_budget,
            is_cpu=is_cpu,
        )
    )
    b_eff_host_bytes = (
        min(float(c_fac_bytes), _b_disk_stage) if b_can_disk_spill else float(c_fac_bytes)
    )
    can_spill_b = bool(
        (not is_cpu) and factor_on_face and n_v == 1 and Q > 1
        and (b_can_disk_spill or (c_fac_bytes <= _HOST_BUDGET_FRACTION * raw_host_budget))
    )
    from distrib_la import distributed_tile_multiplier as _dist_tile_mult
    _eigh_mult_b = _dist_tile_mult(plat_u, "eigh", n_q=1, include_operand=True)
    _fac_must_vacate_f = bool(
        factor_on_face and n_v == 1 and Q > 1
        and ((_eigh_mult_b * _c128(1, mu, mu, shard=P_)
              + float(psi_face_bytes)) > float(budget))
    )
    _fac_f_host = float(psi_face_bytes) if _fac_must_vacate_f else 0.0
    t1_nob = None

    if force_source is None:
        if t1_res_fits and not vq_will_1q:
            selected_source = 'resident'
            b_host_staged = False
        else:
            if (
                can_spill_b
                and ((psi_bytes + b_eff_host_bytes) <= _HOST_TRANSIENT_FRACTION * raw_host_budget)
                and ((psi_bytes + b_eff_host_bytes + _fac_f_host) <= raw_host_budget)
            ):
                t1_nob = _size_tier('resident', dev_psi_bytes=psi_bytes, nb_stage0=nb,
                                    base_total=base_no_b)
            t1_nob_fits = bool(
                t1_nob is not None and t1_nob['fits'] and (t1_nob['need_min'] <= 0.85 * target)
            )
            if t1_nob_fits:
                selected_source = 'resident'
                b_host_staged = True
            elif t1_res_fits:
                selected_source = 'resident'
                b_host_staged = False
            elif (not is_cpu) and (psi_bytes <= _HOST_BUDGET_FRACTION * raw_host_budget):
                t2_b_host = bool(
                    can_spill_b
                    and ((psi_bytes + b_eff_host_bytes) <= _HOST_BUDGET_FRACTION * raw_host_budget)
                    and ((psi_bytes + b_eff_host_bytes + _fac_f_host) <= raw_host_budget)
                )
                if t2_b_host or (not can_spill_b):
                    selected_source = 'host'
                    b_host_staged = t2_b_host
                elif vq_will_1q:
                    # B must be host-staged for 1-q V_q anyway; never dump B onto HBM in
                    # Tier-2 (which crushes mu-batches and explodes H2D traffic).
                    selected_source = 'host_passes'
                    b_host_staged = True
                else:
                    # Compare Tier-2 (B on HBM) vs Tier-3 (host_passes with B on host):
                    # promote to Tier-3 whenever Tier-2 fails to fit or moves more H2D / batches.
                    t2_cand = _size_tier(
                        'host', dev_psi_bytes=0.0, nb_stage0=nb, base_total=base_with_b)
                    t3_cand = _size_tier(
                        'host_passes', dev_psi_bytes=0.0, nb_stage0=nb, base_total=base_no_b)
                    t2_h2d = float(t2_cand['n_batch']) * float(psi_bytes)
                    t3_stream = (
                        2.0 * float(psi_l_bytes) + float(psi_r_extra_bytes)
                        if nb_r_extra_logical > 0 else 2.0 * float(psi_bytes)
                    )
                    t3_h2d = float(t3_cand['n_batch']) * t3_stream
                    if (not t2_cand['fits']) or (t3_h2d <= t2_h2d) or (t3_cand['n_batch'] < t2_cand['n_batch']):
                        selected_source = 'host_passes'
                        b_host_staged = True
                    else:
                        selected_source = 'host'
                        b_host_staged = False
            elif not is_cpu:
                selected_source = 'host_passes'
                b_host_staged = bool(can_spill_b)
            else:
                selected_source = 'device_passes'
                b_host_staged = False
    else:
        selected_source = force_source
        b_host_staged = bool(
            can_spill_b and (
                force_source == 'host_passes'
                or (force_source == 'host'
                    and (psi_bytes + b_eff_host_bytes) <= _HOST_BUDGET_FRACTION * raw_host_budget)
            )
        )

    b_host_bytes = (
        float(b_eff_host_bytes) if (b_host_staged and selected_source in ('resident', 'host')) else 0.0
    )
    include_c_in_base = not (b_host_staged or selected_source in ('host_passes', 'device_passes'))
    base_sel = base_with_b if include_c_in_base else base_no_b

    # Size G-tile after b_host_staged is resolved: unify face-layout pricing across
    # both 1-q host V_q and resident face paths (including Q=1 at high P) so _b_bh's
    # 4 * (mu / px) all-gather/GEMM intermediates are NEVER omitted when scaling up P.
    # Face ZStore only requires g_tile % py == 0 (never inflated to P = px * py), and
    # balancing n_Gt = ceil(N_G / g_max) eliminates tiny tail G-tiles.
    will_1q_v = bool(
        can_spill_b and (b_host_staged or (vq_will_1q and force_source != 'resident'))
    )
    _mshape = getattr(mesh_xy, "shape", None)
    px = (
        max(1, int(_mshape["x"]))
        if (isinstance(_mshape, Mapping) and "x" in _mshape)
        else max(1, math.isqrt(P_))
    )
    py = (
        max(1, int(_mshape["y"]))
        if (isinstance(_mshape, Mapping) and "y" in _mshape)
        else max(1, P_ // max(1, px))
    )
    q_g_eff = 1 if will_1q_v else (Q if factor_on_face else Q_pad)
    if factor_on_face or will_1q_v:
        per_g = 3.0 * _c128(q_g_eff, mu, 1, shard=P_) + 4.0 * _c128(1, mu, 1, shard=px)
        g_align = py
    else:
        per_g = 6.0 * _c128(q_g_eff, mu, 1, shard=P_)
        g_align = P_
    g_tile = _even_g_tile(per_g, N_G, g_align, target)
    n_Gt = math.ceil(N_G / g_tile)

    def _resolve_tier_and_store(g_tile_cur: int, n_Gt_cur: int, *, force_disk: bool = False):
        n_r_passes_l = 1
        r_pass_bands_l = 0
        psi_host_bytes_l = 0.0
        if selected_source == 'resident':
            sel_l = t1_nob if b_host_staged else t1_res
        elif selected_source == 'host':
            sel_l = _size_tier('host', dev_psi_bytes=0.0, nb_stage0=nb, base_total=base_sel)
            psi_host_bytes_l = float(psi_bytes)
        elif selected_source == 'host_passes':
            prelim = _size_tier('host_passes', dev_psi_bytes=0.0, nb_stage0=nb, base_total=base_no_b)
            b_t3_reserve = float(b_eff_host_bytes) if b_host_staged else 0.0
            prelim_store, prelim_place = zstore_layout(
                Q, prelim['n_batch'] * prelim['b'], n_Gt_cur * g_tile_cur,
                n_vertex=n_v, n_ranks=P_,
                host_budget_bytes=max(0.0, raw_host_budget - b_t3_reserve))
            if ((not force_disk)
                    and prelim_place == 'host'
                    and prelim_store <= 0.50 * raw_host_budget
                    and (raw_host_budget - b_host_bytes - prelim_store - psi_l_bytes - staging_reserve)
                    > 0.10 * raw_host_budget):
                zstore_reserve = prelim_store
            else:
                zstore_reserve = 0.0
            if nb_r_extra_logical > 0:
                slab_budget = max(
                    0.0, raw_host_budget - b_host_bytes - zstore_reserve - psi_l_bytes - staging_reserve)
                if slab_budget > 0.0:
                    # Z-before-B frees psi(G) before host B is allocated (b_host_bytes == 0),
                    # so allow a single pass (n_r_passes == 1) when all extra right bands fit
                    # inside slab_budget (0 ZStore reads, 0 ZStore re-writes).
                    n_r_passes_l = max(1, int(math.ceil(psi_r_extra_bytes / slab_budget)))
                else:
                    per_b = max(1.0, _c128(n_p, 1, ns, Gp))
                    n_r_passes_l = max(2, int(math.ceil(
                        nb_r_extra_logical / max(P_, int(max(0.25 * raw_host_budget, per_b) // per_b)))))
                n_r_passes_l = min(n_r_passes_l, max(1, nb_r_extra_logical))
                r_pass_bands_l = max(1, int(math.ceil(nb_r_extra_logical / n_r_passes_l)))
                r_slab_car = padded_axis(r_pass_bands_l, P_, name="route-G Tier-3 right slab").carrier
                psi_host_bytes_l = float(psi_l_bytes + _c128(n_p, r_slab_car, ns, Gp))
                while (n_r_passes_l < nb_r_extra_logical
                       and slab_budget > 0.0
                       and (psi_host_bytes_l + b_host_bytes + zstore_reserve + staging_reserve)
                       > raw_host_budget):
                    n_r_passes_l += 1
                    r_pass_bands_l = max(1, int(math.ceil(nb_r_extra_logical / n_r_passes_l)))
                    r_slab_car = padded_axis(r_pass_bands_l, P_, name="route-G Tier-3 right slab").carrier
                    psi_host_bytes_l = float(psi_l_bytes + _c128(n_p, r_slab_car, ns, Gp))
            else:
                # Symmetric L == R block decomposition: allow 1 slab when whole psi fits
                # in Z-before-B Tier-3 (0 off-diagonal re-reads), else M >= 2 blocks with
                # 2 slabs held simultaneously in off-diagonal passes.
                avail_two = max(0.0, raw_host_budget - b_host_bytes - zstore_reserve - staging_reserve)
                if psi_bytes <= avail_two:
                    n_r_passes_l = 1
                    r_pass_bands_l = nb_logical
                    r_slab_car = nb
                    psi_host_bytes_l = float(psi_bytes)
                else:
                    n_r_passes_l = max(2, int(math.ceil(2.0 * psi_bytes / max(avail_two, 1.0))))
                    n_r_passes_l = min(n_r_passes_l, max(2, nb_logical))
                    r_pass_bands_l = max(1, int(math.ceil(nb_logical / n_r_passes_l)))
                    r_slab_car = padded_axis(r_pass_bands_l, P_, name="route-G Tier-3 sym slab").carrier
                    psi_host_bytes_l = float(2.0 * _c128(n_p, r_slab_car, ns, Gp))
            sel_l = _size_tier(
                'host_passes', dev_psi_bytes=0.0,
                nb_stage0=max(nb_l_car, r_slab_car), base_total=base_no_b)
        else:
            # CPU Tier 3 ('device_passes'): direct JAX CPU arrays, zero io_callback copy.
            ws_l = _size_tier(
                'device_passes', dev_psi_bytes=psi_l_bytes, nb_stage0=nb,
                base_total=base_no_b)['need_min']
            if nb_r_extra_logical > 0:
                cpu_slab_budget = max(0.0, 0.85 * target - ws_l)
                if cpu_slab_budget > 0.0:
                    n_r_passes_l = max(2, int(math.ceil(psi_r_extra_bytes / cpu_slab_budget)))
                else:
                    n_r_passes_l = max(2, int(math.ceil(psi_r_extra_bytes / max(0.25 * target, 1.0))))
                n_r_passes_l = min(n_r_passes_l, max(2, nb_r_extra_logical))
                r_pass_bands_l = max(1, int(math.ceil(nb_r_extra_logical / n_r_passes_l)))
                r_slab_car = padded_axis(r_pass_bands_l, P_, name="route-G CPU Tier-3 right slab").carrier
                dev_psi_pass = float(psi_l_bytes + _c128(n_p, r_slab_car, ns, Gp))
            else:
                ws_no_psi = _size_tier(
                    'device_passes', dev_psi_bytes=0.0, nb_stage0=nb,
                    base_total=base_no_b)['need_min']
                avail_two = max(0.0, 0.85 * target - ws_no_psi)
                n_r_passes_l = max(2, int(math.ceil(2.0 * psi_bytes / max(avail_two, 1.0))))
                n_r_passes_l = min(n_r_passes_l, max(2, nb_logical))
                r_pass_bands_l = max(1, int(math.ceil(nb_logical / n_r_passes_l)))
                r_slab_car = padded_axis(r_pass_bands_l, P_, name="route-G CPU Tier-3 sym slab").carrier
                dev_psi_pass = float(2.0 * _c128(n_p, r_slab_car, ns, Gp))
            sel_l = _size_tier(
                'device_passes', dev_psi_bytes=dev_psi_pass,
                nb_stage0=max(nb_l_car, r_slab_car), base_total=base_no_b)
            psi_host_bytes_l = 0.0

        br_l = dict(base_no_b_terms)
        if include_c_in_base:
            br_l["C factor"] = c_fac_bytes
        if selected_source == 'resident':
            br_l["conj ψ(G) slice (resident)"] = psi_bytes
        elif selected_source == 'device_passes':
            br_l["conj ψ(G) slice (device_passes)"] = sel_l['dev_psi_bytes']
        br_l.update(sel_l['ws'])
        hwm_l = sum(br_l.values())

        # ZStore host RAM budget:
        # - On CPU, device RAM == host RAM: cap ZStore to remaining budget above hwm.
        # - On GPU Tier 3 ('host_passes'), ZStore coexists first with psi_host_bytes + staging_reserve
        #   and then (after slabs are freed) with B_host (c_fac_bytes when b_host_staged=True).
        # - On GPU Tier 2 ('host'), reserve psi_host_bytes + b_host_bytes + staging_reserve.
        # - On GPU Tier 1 with b_host_staged, reserve b_host_bytes out of host RAM.
        if is_cpu:
            eff_hb_l = min(raw_host_budget, max(0.0, target - hwm_l))
        elif selected_source == 'host_passes':
            t3_reserve = max(
                psi_host_bytes_l + staging_reserve,
                float(b_eff_host_bytes) if b_host_staged else 0.0,
            )
            eff_hb_l = max(0.0, raw_host_budget - t3_reserve)
        elif selected_source == 'host':
            eff_hb_l = max(
                0.0, raw_host_budget - psi_host_bytes_l - b_host_bytes - staging_reserve)
        else:
            eff_hb_l = max(0.0, raw_host_budget - b_host_bytes)

        store_l, placement_l = zstore_layout(
            Q, sel_l['n_batch'] * sel_l['b'], n_Gt_cur * g_tile_cur, n_vertex=n_v, n_ranks=P_,
            host_budget_bytes=eff_hb_l)
        if force_disk:
            placement_l = 'disk'
        return (sel_l, br_l, hwm_l, eff_hb_l, store_l, placement_l,
                n_r_passes_l, r_pass_bands_l, psi_host_bytes_l)

    (sel, br, hwm, eff_host_budget, store, placement,
     n_r_passes, r_pass_bands, psi_host_bytes) = _resolve_tier_and_store(g_tile, n_Gt)
    if placement == 'disk':
        # Cap disk-ZStore g_tile so each 1-q face ZStore.read_tile GPU/H2D slab stays
        # <= kReadRetainBudget (256 MiB/rank), avoiding repeated synchronous
        # cudaMallocHost/cudaFreeHost stalls and reducing peak HBM.  ZDiskSpill's
        # read coalescer (k_gt in _slab_io_contig.py) is decoupled from this 256 MiB
        # per-tile cap and independently coalesces up to 1 GiB when atom_bytes < 8 MiB.
        # Preserve strict P_-divisibility so g_tile % py == 0 always holds on the mesh.
        mu_slots = max(mu, sel['n_batch'] * sel['b'])
        per_g_read = _c128(1, mu_slots, 1, shard=P_)
        max_g_read = int(_ZSTORE_DISK_READ_RETAIN_BYTES // max(per_g_read, 1.0))
        g_disk_cap = max(P_, (max_g_read // P_) * P_)
        if g_tile > g_disk_cap:
            n_Gt = math.ceil(N_G / g_disk_cap)
            g_tile = min(
                g_disk_cap,
                max(P_, math.ceil(math.ceil(N_G / n_Gt) / P_) * P_),
            )
            n_Gt = math.ceil(N_G / g_tile)
            # Recompute hwm / n_r_passes / zstore_reserve / store consistently with shrunk g_tile,
            # keeping placement='disk' monotonically (never flip back to 'host' due to less padding).
            (sel, br, hwm, eff_host_budget, store, placement,
             n_r_passes, r_pass_bands, psi_host_bytes) = _resolve_tier_and_store(
                g_tile, n_Gt, force_disk=True)

    b = sel['b']
    n_batch = sel['n_batch']
    n_pg = sel['n_pg']
    c_out = sel['c_out']
    n_blk = sel['n_blk']
    fits = sel['fits']
    n_pc = sel['n_pc']
    n_ch0 = sel['n_ch0']
    need_min = sel['need_min']
    working_set = sel['working_set']
    p_chunk = sel['p_chunk']
    plane_tile_bytes = sel['plane_tile_bytes']
    if not fits:
        from lxkit import memory
        memory.admit(f"zeta mu-batch ({b // P_} centroids per owner, whole orbits of up "
                     f"to {c_orb}, {c_out} row(s) x {n_blk} plane block(s))",
                     memory.priced(hwm, "closed form"), target)

    green = _c128(nk, ns * ns, mu, mu, shard=P_)
    t_a2a_floor = mu * n_lr * _c128(n_p, ns, 1, ns, Gp) / comm_model.BETA_BPS
    store_total = n_v * Q * mu * N_G * 16.0
    transfer = {
        f"pair-projector all-to-all (floor {t_a2a_floor:.0f} s)":
            mu * n_lr * _c128(n_p, ns, 1, ns, Gp),
        f"X_B psum ({_c128(n_p, nb, ns, b) / 1e6:.0f} MB per batch, "
        f"{n_ch0} parent chunk(s))":
            mu * _c128(n_p, nb, ns, 1),
        "Z store write": store_total / P_, "Z store read": store_total / P_,
    }
    if selected_source == 'host':
        transfer["psi(G) H2D stream"] = float(n_batch) * float(psi_bytes)
    elif selected_source == 'host_passes':
        if nb_r_extra_logical > 0:
            stream_per_batch = float(n_r_passes) * float(psi_l_bytes) + float(psi_r_extra_bytes)
        else:
            stream_per_batch = float(n_r_passes) * float(psi_bytes)
        transfer["psi(G) H2D stream"] = float(n_batch) * stream_per_batch

    load_bc = route_g_load_band_chunk(n_p, nb, ns, psi_ngkmax, P_)
    return MuBatchPlan(
        green_tile_bytes=float(green), min_config_bytes=float(need_min),
        collectives_per_batch=2 * n_ch0,
        store_bytes=float(store), host_budget_bytes=float(eff_host_budget),
        min_call_bytes=float(min(_c128(n_pc, nb, ns, b), n_lr * _c128(n_pc, ns, b, ns, Gp))),
        min_efficient_bytes=comm_model.min_efficient_payload(P_ - 1),
        n_vertex=n_v, route='G', source=selected_source, band_chunk=int(load_bc), k_chunk=int(nk),
        working_set=working_set, p_chunk=p_chunk, min_c=int(c_orb), c_out=int(c_out), n_blk=int(n_blk),
        plane_tile_bytes=float(plane_tile_bytes),
        b=int(b), n_batch=int(n_batch), r_sub=int(n_pg), row_chunk=0, n_planes=int(n_a),
        g_tile=int(g_tile), placement=placement,
        hwm_bytes=float(hwm), budget_bytes=float(budget),
        target_bytes=float(target), breakdown=br, transfer=transfer,
        psi_host_bytes=float(psi_host_bytes),
        n_r_passes=int(n_r_passes),
        r_pass_bands=int(r_pass_bands),
        b_host_staged=bool(b_host_staged),
        b_host_bytes=float(b_host_bytes),
        n_ranks=int(P_))


def _balanced(n: int, fit: int) -> int:
    """Units per chunk when ``n`` units go in chunks of at most ``fit``: the
    fewest chunks, balanced (``ceil(n / ceil(n / fit))``)."""
    return -(-int(n) // -(-int(n) // max(int(fit), 1)))


def _plane_stage(working_set, target, *, c_plan: int, c_src: int, n_pg: int,
                 n_planes: int, n_ranks: int,
                 plane_tile_bytes: float = 0.0) -> tuple[int, int, bool]:
    """The owner's plane stage ``(c_out, n_blk, fits)`` for bins of ``c_src`` rows.

    ``c_out`` is the widest balanced chunk of the ``c_src`` rows, at most
    ``c_plan``, whose working set fits ``row_cap`` with the whole plane axis in
    one block.  ``row_cap`` caps free row-streaming at ``plane_tile_bytes``
    (or the source stage ``at(0, 1)`` when larger, never above ``cap``), so the
    joint ``(c_out, n_pg)`` working set stays fixed-tile bounded and budget-
    independent.  Plane-axis splitting (``n_blk > 1``, which redoes the unfold)
    activates only when even one row exceeds the device budget ``cap``.
    ``fits`` says whether the returned split is within ``target``.
    """
    P_, c_src = int(n_ranks), int(c_src)
    c_plan = max(1, int(c_plan))
    n_grp = -(-int(n_planes) // int(n_pg))
    at = lambda c_out, n_blk: working_set(P_ * c_src, n_pg, c_out, n_blk)
    cap = max(float(target), at(1, n_grp))
    row_cap = (min(cap, max(at(0, 1), float(plane_tile_bytes)))
               if plane_tile_bytes > 0.0 else cap)
    for n_ch in range(-(-c_src // c_plan), c_src + 1):
        co = -(-c_src // n_ch)
        if at(co, 1) <= row_cap:
            return co, 1, at(co, 1) <= target
    if at(1, 1) <= cap:
        return 1, 1, at(1, 1) <= target
    n_blk = next((n for n in range(2, n_grp) if at(1, n) <= cap), n_grp)
    return 1, n_blk, at(1, n_blk) <= target


def route_g_plane_chunk(plan: MuBatchPlan, c_src: int, n_ranks: int) -> tuple[int, int]:
    """The owner's plane stage ``(c_out, n_blk)`` for the packed whole-orbit bins of ``c_src`` rows.

    The fit packs whole centroid orbits per owner
    (:func:`isdf.zeta_mubatch.best_owner_orbit_batches`) into bins of at most
    the planned ``c = b/P``, which the planner floors at the widest orbit.
    The owner streams its rows through the planes in balanced chunks of
    ``c_out ≤ c`` (:func:`_plane_stage`), so the D cylinder, plane group and
    k-convolution stay within its cap (the fixed plane-tile ceiling, or the
    source stage / target); the source rows (X_B, pair projectors, Z rows) are
    priced at ``P·c_src``.  A split that does not fit
    was already announced by the planner at its own (wider) batch; a packed
    bin wider than the plan's, which the plan did not price, prints one
    warning line here.
    """
    P_ = int(n_ranks)
    c_plan = max(1, int(plan.b) // P_)
    c_out, n_blk, fits = _plane_stage(
        plan.working_set, plan.target_bytes, c_plan=c_plan, c_src=c_src,
        n_pg=int(plan.r_sub), n_planes=int(plan.n_planes), n_ranks=P_,
        plane_tile_bytes=float(getattr(plan, "plane_tile_bytes", 0.0)))
    if not fits and int(c_src) > c_plan:
        from lxkit import memory
        memory.admit(f"zeta mu-batch orbit bins ({int(c_src)} centroids per owner)",
                     memory.priced(plan.working_set(P_ * int(c_src), int(plan.r_sub), c_out, n_blk),
                                   "closed form"), plan.target_bytes)
    return c_out, n_blk
