"""Metric-aligned charge/current weights for ISDF centroid selection.

For the same left/right band windows used by candidate pruning, this module
builds the diagonal of the q=0 feature Gram and leaves the final square root
to the driver.  Band pairs are never materialised: each k point is contracted
into one band-summed spinor density matrix per window by the density scan of
:func:`gw.qsgw_density.rho_from_wfns`, with unit weights over the window.
"""

from __future__ import annotations

import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from common.bispinor_init import ALPHA_FS, NO_PAIR_DIRAC_CURRENT_MODEL
from common.gamma_matrices import gamma_apply, gamma_perm_phase
from common.log import get_logger

log = get_logger(__name__)

_GAMMA_MODES = ("charge", "transverse")
_DEFAULT_PSI_STASH_MAX_BYTES_PER_RANK = 12 << 30
_PSI_STASH_MAX_BYTES_PER_RANK = _DEFAULT_PSI_STASH_MAX_BYTES_PER_RANK  # default/override; scales with host RAM


def _psi_stash_cap_bytes(*, host_bytes: float | None = None, fraction: float = 0.25) -> float:
    """Dynamic per-process host cap for ``--refine coulomb`` psi stash (honors explicit overrides)."""
    if int(_PSI_STASH_MAX_BYTES_PER_RANK) != _DEFAULT_PSI_STASH_MAX_BYTES_PER_RANK:
        return float(_PSI_STASH_MAX_BYTES_PER_RANK)
    if host_bytes is None:
        from common.gpu_utils import host_bytes_per_process
        avail = float(host_bytes_per_process(1.0))
        if np.isfinite(avail) and 0.0 < avail < 1e20:
            host_bytes = avail
    if host_bytes is not None and float(host_bytes) > 0.0:
        return float(fraction) * float(host_bytes)
    return float(_PSI_STASH_MAX_BYTES_PER_RANK)


@jax.jit
def _charge_metric_diagonal(density_left, density_right, wavefunction_scale):
    """Return ``Tr(D_L D_R)`` in physical wavefunction normalisation."""
    out = jnp.real(jnp.sum(
        density_left * jnp.swapaxes(density_right, 0, 1), axis=(0, 1)))
    density_scale = jnp.asarray(wavefunction_scale, dtype=jnp.float64) ** 2
    return out * jnp.square(density_scale)


@jax.jit
def _transverse_metric_diagonal(
    density_left,
    density_right,
    wavefunction_scale,
):
    """Return ``sum_i Tr(D_L alpha_i D_R alpha_i) / alpha_fs^2``."""
    out = jnp.zeros(density_left.shape[-3:], dtype=jnp.float64)
    for mu in (1, 2, 3):
        perm, phase = gamma_perm_phase(mu)
        alpha_left = gamma_apply(density_left, perm, phase, axis=0)
        alpha_right = gamma_apply(density_right, perm, phase, axis=0)
        out = out + jnp.real(jnp.sum(
            alpha_left * jnp.swapaxes(alpha_right, 0, 1), axis=(0, 1)))
    current_scale = (
        jnp.asarray(wavefunction_scale, dtype=jnp.float64) ** 2 / ALPHA_FS)
    return out * jnp.square(current_scale)


@partial(jax.jit, static_argnames=("mode",), donate_argnums=(0,))
def _accumulate_metric_rows(row_fields, density_left, density_right,
                            row_weights, *, mode):
    """``A_g += sum_k W[k, g] Tr(D_Lk Gamma D_Rk Gamma)`` for one k chunk.

    ``density_*`` are ``(K, ns, ns, nx, ny, nz)`` per-k spinor density
    matrices already in physical normalisation (scale 1 below);
    ``row_weights`` is ``(K, n_rows)``, the full-BZ member weight of each
    chunk parent under each distinct symmetry row; ``row_fields`` is
    ``(n_rows, nx*ny*nz)``.
    """
    kernel = (_charge_metric_diagonal if mode == "charge"
              else _transverse_metric_diagonal)
    fields = jax.vmap(lambda left, right: kernel(left, right, 1.0))(
        density_left, density_right)
    return row_fields + jnp.einsum(
        "kg,kr->gr", row_weights,
        fields.reshape(fields.shape[0], -1), optimize=True)


@partial(jax.jit, donate_argnums=(0,))
def _accumulate_grid_pullback(accumulator, field, pullback, member_weight):
    """Add one service-owned scalar pullback without a host field copy."""
    return accumulator + member_weight * field.reshape(-1)[pullback]


@jax.jit
def _spin_trace(density):
    """Return ``Re tr_sigma(density)`` for ``(..., K, ns, ns, nx, ny, nz)`` (large block for ``ns=4``)."""
    d_use = density[..., :2, :2, :, :, :] if int(density.shape[-4]) == 4 else density
    return jnp.real(jnp.trace(d_use, axis1=-5, axis2=-4))


@partial(jax.jit, donate_argnums=(0,))
def _accumulate_density_rows(row_fields, density, row_weights):
    """``A_g += sum_k W[k, g] tr_sigma D_k`` for one k chunk: the density of
    one band window (large-component trace for ``ns=4`` bispinor matrices).
    ``density`` is ``(K, ns, ns, nx, ny, nz)``, ``row_weights`` ``(K, n_rows)``,
    ``row_fields`` ``(n_rows, nx*ny*nz)``."""
    d_use = density[:, :2, :2] if int(density.shape[1]) == 4 else density
    rho = jnp.real(jnp.trace(d_use, axis1=1, axis2=2))
    return row_fields + jnp.einsum(
        "kg,kr->gr", row_weights, rho.reshape(rho.shape[0], -1), optimize=True)


@partial(jax.jit, donate_argnums=(0,))
def _accumulate_scalar_density_rows(row_fields, rho_k, row_weights):
    """``A_g += sum_k W[k, g] rho_k`` for one k chunk.

    ``rho_k`` is ``(K, nx, ny, nz)`` float64, ``row_weights`` ``(K, n_rows)``,
    ``row_fields`` ``(n_rows, nx*ny*nz)``.
    """
    return row_fields + jnp.einsum(
        "kg,kr->gr", row_weights, rho_k.reshape(rho_k.shape[0], -1),
        optimize=True)


@partial(jax.jit, donate_argnums=(0,))
def _accumulate_density_matrix(accumulator, part):
    """Add one band tile, reusing the old running density's buffer."""
    return accumulator + part


def _add_to_slots(accumulators, slots, part):
    """Accumulate ``part`` into each slot in ``slots`` without aliasing buffers."""
    used = False
    for slot in slots:
        if accumulators[slot] is None:
            accumulators[slot] = part if not used else jnp.copy(part)
            used = True
        else:
            accumulators[slot] = _accumulate_density_matrix(
                accumulators[slot], part)


def _validated_range(band_range, nbands: int, name: str) -> tuple[int, int]:
    if len(band_range) != 2:
        raise ValueError(f"{name} must be a 0-based half-open pair")
    lo, hi = (int(v) for v in band_range)
    if lo < 0 or hi <= lo or hi > int(nbands):
        raise ValueError(
            f"{name} must be a nonempty subset of [0,{int(nbands)}); "
            f"got {(lo, hi)}")
    return lo, hi


def _quadrature_tables(wfn, sym):
    """Return authenticated star rows, their weights and the full-BZ quadrature.

    Two WFN k storages reach this function and they normalise DIFFERENTLY.
    The distinguishing fact is whether the raw WFN k axis is the irreducible
    wedge or the whole grid, i.e. ``wfn.nkpts`` against ``sym.nk_tot``:

    * **IBZ storage** (``wfn.nkpts < sym.nk_tot``): a file row carries its
      file-star weight. The file wedge can contain several rows of one
      authenticated SymMaps star (for example separate raw TR partners).
      Sum those weights at their canonical parent, using the service's exact
      file-to-full-grid indices, then assign ``w_star / n_members``.
    * **Full-BZ storage** (``wfn.nkpts == sym.nk_tot``): every point of the
      grid is stored and ``kweights`` IS the full-BZ quadrature already.
      Each member keeps its own stored weight; the parents cover only
      ``n_parents / nk_tot`` of it by construction, so the IBZ precondition
      is not merely unnecessary here, it is false for every unfolded NSCF
      grid.  Requiring it would refuse every such WFN.

    The two branches coincide wherever they overlap: a full-BZ file whose
    stars are all singletons hits ``w_parent / 1 == w_member``, so the
    discriminant never changes an answer it did not have to change.

    Returns ``(parents_used, star_plan, full_weights)``.  ``star_plan[parent]``
    is ``(sym_rows, member_weights)``, aligned row by row, and is the ONLY
    place member weights are formed — the metric builder consumes it rather
    than re-deriving the same normalisation.  ``full_weights`` is the
    normalised full-BZ quadrature indexed by full-BZ k.
    """
    from symmetry_maps import star_tables_of

    parent_for_k, sym_row_for_k, _ = star_tables_of(sym)
    nk_full = int(sym.nk_tot)
    nk_raw = int(wfn.nkpts)
    if parent_for_k.shape != (nk_full,) or sym_row_for_k.shape != (nk_full,):
        raise ValueError(
            "SymMaps full-k tables disagree with nk_tot: "
            f"irr_idx_k={parent_for_k.shape}, sym_idx_k={sym_row_for_k.shape}, "
            f"nk_tot={nk_full}")
    if np.any(parent_for_k < 0) or np.any(parent_for_k >= nk_raw):
        raise ValueError(
            "SymMaps.irr_idx_k contains a row outside the raw WFN k axis "
            f"[0,{nk_raw})")
    parents_used = np.unique(parent_for_k)
    if parents_used.size == 0:
        raise ValueError("SymMaps contains no full-BZ parent rows")

    kweights = np.asarray(wfn.kweights, dtype=np.float64)
    if kweights.shape != (nk_raw,):
        raise ValueError(
            "WfnLoader.kweights must have one entry per raw WFN k row; "
            f"got {kweights.shape}, expected {(nk_raw,)}")
    weight_sum = float(kweights.sum())
    if (not np.all(np.isfinite(kweights)) or np.any(kweights < 0.0)
            or not np.isfinite(weight_sum) or weight_sum <= 0.0):
        raise ValueError(
            "WfnLoader.kweights must be finite, nonnegative, and have "
            f"positive sum; got sum={weight_sum}")
    kweights = kweights / weight_sum

    full_bz_storage = nk_raw == nk_full
    full_weights = np.empty(nk_full, dtype=np.float64)
    if full_bz_storage:
        # The raw axis IS the full BZ, so a parent must be its own star
        # representative.  If it is not, the two index spaces are not the
        # same axis and no weight assignment here would mean anything.
        fixed_points = parent_for_k[parents_used]
        if not np.array_equal(fixed_points, parents_used):
            raise ValueError(
                "full-BZ WFN storage (nkpts == nk_tot == "
                f"{nk_full}) requires SymMaps.irr_idx_k to map every star "
                "parent to itself, so that the full-BZ and raw WFN k axes "
                f"are the same axis; got irr_idx_k[{parents_used.tolist()}] "
                f"= {fixed_points.tolist()}")
        full_weights[:] = kweights
    else:
        file_rows = np.asarray(sym.kirr_fullids)
        if (file_rows.shape != (nk_raw,) or file_rows.dtype.kind not in "iu"
                or np.any(file_rows < 0) or np.any(file_rows >= nk_full)
                or np.unique(file_rows).size != nk_raw):
            raise ValueError(
                "SymMaps.kirr_fullids must give one distinct exact full-BZ "
                f"row for each raw WFN k row; got shape={file_rows.shape}")
        file_parents = parent_for_k[file_rows]
        if not np.array_equal(file_parents[parents_used], parents_used):
            raise ValueError(
                "SymMaps canonical star parents do not map their own stored "
                "k points to themselves")
        parent_weights = np.bincount(
            file_parents, weights=kweights, minlength=nk_raw)
        used_weight = float(parent_weights[parents_used].sum())
        if not np.isclose(used_weight, 1.0, rtol=1.0e-12, atol=1.0e-14):
            raise ValueError(
                "SymMaps canonical parents omit WFN quadrature weight after "
                "exact file-row folding: "
                f"selected normalized weight={used_weight:.17g}, want 1")
        for parent in parents_used:
            member_rows = np.flatnonzero(parent_for_k == parent)
            full_weights[member_rows] = (
                float(parent_weights[parent]) / float(member_rows.size))

    if not np.isclose(full_weights.sum(), 1.0, rtol=1.0e-12, atol=1.0e-14):
        raise ValueError(
            "expanded full-BZ quadrature weights do not sum to one: "
            f"sum={full_weights.sum():.17g}")

    star_plan = {}
    for parent in parents_used:
        member_rows = np.flatnonzero(parent_for_k == parent)
        star_plan[int(parent)] = (
            np.asarray(sym_row_for_k[member_rows], dtype=np.int32),
            np.asarray(full_weights[member_rows], dtype=np.float64))
    return parents_used, star_plan, full_weights


def full_k_quadrature_weights(wfn, sym) -> np.ndarray:
    """Normalised full-BZ quadrature weight of every unfolded k point.

    IBZ storage folds file-row weights to canonical stars and spreads each
    star weight uniformly over its members; full-BZ
    storage passes the stored weights through.  See :func:`_quadrature_tables`.
    """
    return _quadrature_tables(wfn, sym)[2].copy()


def _metric_chunk_plan(
    *,
    n_parents: int,
    n_bands: int,
    n_band_shards: int,
    ns: int,
    ngkmax: int,
    n_grid: int,
    n_windows: int,
    n_scalar_windows: int = 0,
    room_bytes: float | int | None = None,
) -> tuple[int, int, int]:
    """Return ``(k_chunk, band_chunk, budget_bytes)`` for the metric scan.

    One fixed tile (:data:`runtime.tiles.TILE_BYTES`) bounds the scan's FFT
    box transient, and a deterministic quantized tile (``{1, 2, 4} * TILE_BYTES``
    bounded by ``0.15 * room_bytes`` when live device room is supplied, else
    ``TILE_BYTES``) bounds the resident k chunk so multi-k WFN reads stay
    contiguous whenever device memory permits while preserving TASTE 96
    chunking determinism.  The density scan transforms every local band of
    one k at once, ``2 * nb/P * ns * N_grid`` complex values, so the band
    chunk bounds that transient.  A k chunk holds its ``psi(G)`` band shard
    plus the local per-k density matrices and their reduction buffer.
    """
    from runtime.padding import bounded_partition_tile
    from runtime.tiles import TILE_BYTES

    c128 = np.dtype(np.complex128).itemsize
    f64 = np.dtype(np.float64).itemsize
    fft_tile_budget = TILE_BYTES
    k_budget = TILE_BYTES
    if room_bytes is not None and float(room_bytes) > 0.0:
        cap_room = min(4 * TILE_BYTES, int(0.15 * float(room_bytes)))
        for mult in (2, 4):
            if mult * TILE_BYTES <= cap_room:
                k_budget = mult * TILE_BYTES
    budget = fft_tile_budget + k_budget
    per_band = 2 * int(ns) * int(n_grid) * c128
    local_bands = max(1, fft_tile_budget // per_band)
    band_chunk = int(min(int(n_bands), local_bands * int(n_band_shards)))
    local_chunk = -(-band_chunk // int(n_band_shards))
    per_k_psi_band = max(1, int(ns) * int(ngkmax) * c128)
    per_k_fixed = (2 * int(n_windows) * int(ns) ** 2 * int(n_grid) * c128
                   + 2 * int(n_scalar_windows) * int(n_grid) * f64)
    per_k = local_chunk * per_k_psi_band + per_k_fixed
    k_cap = max(1, k_budget // max(1, per_k))
    k_chunk = bounded_partition_tile(int(n_parents), k_cap, 1)
    # Prime-divisor k_chunk=1 trap: when n_parents is prime (e.g. 5 on 3x3x1 MoS2) and
    # k_cap < n_parents, bounded_partition_tile drops k_chunk all the way to 1 (causing
    # fragmented single-k WFN.h5 reads).  Shrink band_chunk instead so a divisor > 1 (or
    # k_cap > 1) fits inside k_budget and WFN slabs stay contiguous across k.
    if k_chunk == 1 and int(n_parents) > 1:
        n_par_i = int(n_parents)
        divisors = [d for d in range(n_par_i, 1, -1) if n_par_i % d == 0]
        picked = False
        for d in divisors:
            avail_per_k = k_budget // d - per_k_fixed
            local_c_d = avail_per_k // per_k_psi_band
            if local_c_d >= 1:
                band_chunk = int(min(int(n_bands), int(local_c_d) * int(n_band_shards)))
                local_chunk = -(-band_chunk // int(n_band_shards))
                per_k = local_chunk * per_k_psi_band + per_k_fixed
                k_chunk = d
                picked = True
                break
        if not picked and k_cap > 1:
            k_chunk = min(n_par_i, k_cap)
    if per_k > k_budget:
        # One k runs: this route band-shards psi but does not spatially
        # shard the replicated D_k(r).
        from common.gpu_utils import device_budget_bytes
        from lxkit import memory
        if per_k + fft_tile_budget > device_budget_bytes():
            memory.admit("centroid feature metric (one k)",
                         memory.priced(per_k + fft_tile_budget, "closed form"),
                         device_budget_bytes())
    return max(1, k_chunk), band_chunk, budget


def build_feature_metric_diagonal(
    wfn,
    sym,
    band_range_left: tuple[int, int],
    band_range_right: tuple[int, int],
    *,
    gamma_mode: str,
    dist_mesh=None,
    verbose: bool = True,
    return_densities: bool = False,
    density_windows: tuple[tuple[int, int], tuple[int, int]] | None = None,
    retain_psi_out: dict | None = None,
    band_sink=None,
    valence_window: tuple[int, int] | None = None,
    valence_density_out: dict | None = None,
    sketch_unoccupied: tuple[int, int, int, int] | None = None,
):
    """Build the q=0 feature-Gram diagonal on the WFN FFT grid.

    With ``return_densities`` (charge and transverse modes) the return value is
    ``(s, (rho_left, rho_right))``: the densities of the two band windows on
    the FFT grid, ``rho_W(r) = sum_k w_k tr_sigma D_Wk(r)``, from the same
    sweep (the count rule's inputs, :mod:`centroid.count_rule`).  When
    ``density_windows=(d_left, d_right)`` is given alongside
    ``return_densities=True``, ``s`` is built for
    ``(band_range_left, band_range_right)`` while ``(rho_left, rho_right)``
    are built for ``density_windows`` in one single WFN load sweep, one 3D
    IFFT per disjoint band segment (scalar-only outside the metric windows),
    and one symmetry pullback pass.

    The returned field is

    ``s(r)=sum_k w_k sum_{m in L,n in R}|Psi_m^dag Gamma Psi_n|^2
          =sum_k w_k Tr(D_Lk(r) Gamma D_Rk(r) Gamma)``,

    with ``D_Wk(r) = sum_{n in W} Psi_nk(r) Psi_nk(r)^dag`` the spinor
    density matrix of window W at k.  ``Gamma=I`` for charge. For transverse
    current the three ``Gamma=alpha_i/alpha_fs`` channels are summed and
    ``D`` is the ``4x4`` bispinor matrix. The driver uses ``sqrt(s)`` as the
    Lloyd mass. In the one-k, one-component, equal-window limit this is
    exactly the historical band density; over multiple k points it is the
    norm of the k-stacked feature row.

    ``D_Wk`` comes from :func:`gw.qsgw_density.rho_from_wfns` (the density
    scan's local route, ``per_k``) with unit weights over the window: bands
    are sharded over the whole mesh, every rank scans every stored parent,
    and one psum per chunk returns band-complete matrices.  Equal windows
    (every production deck) build one ``D`` and use it on both sides.  Each
    distinct symmetry row accumulates its weighted parent fields, and the
    FFT-grid pullback of that row is applied once at the end.

    ``band_sink`` (the refinement's face step, charge and transverse modes; default ``None``: nothing of
    it runs and the sweep is what it was).  The Coulomb refinement's face
    step needs random combinations of the same bands this sweep loads
    (:mod:`centroid.refine_sketch`), so it is shown every band chunk here
    instead of reading the file a second time: ``band_sink.begin(rows)`` at
    each k chunk (the raw file rows of the chunk), ``band_sink.add(lo, hi,
    psi_g)`` after each load (bands ``[lo, hi)``, band-sharded on the devices,
    only read), ``band_sink.end()`` when the chunk's bands are through.  The
    sink runs its own device programs between the sweep's, the same on every
    process; the weight and the densities do not depend on it.  It excludes
    ``retain_psi_out``: the sink exists so that no process holds the whole
    band window, which is what the stash is.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import timing
    from common.collectives import (device_put_process_local, gather_to_host,
                                    process_rank_world, single_device_mesh)
    from common.sphere_fft import SphereBoxPlan
    from common.wfn_layout import band_sphere_spec
    from gw.qsgw_density import reduce_local_density, rho_from_wfns_local
    from lxkit import memory as _lx_mem
    from runtime.padding import padded_axis
    from wfn_loader import IBZRows, WfnLoader

    if not isinstance(wfn, WfnLoader):
        raise TypeError(
            "build_feature_metric_diagonal requires the driver's open "
            f"WfnLoader; got {type(wfn).__name__}")
    mode = str(gamma_mode).strip().lower()
    if mode not in _GAMMA_MODES:
        raise ValueError(
            f"gamma_mode must be one of {_GAMMA_MODES}; got {gamma_mode!r}")
    if mode == "transverse" and int(wfn.nspinor) != 2:
        raise ValueError(
            "gamma_mode='transverse' requires a two-component Pauli WFN; "
            f"got nspinor={int(wfn.nspinor)}")
    if density_windows is not None and not return_densities:
        raise ValueError("density_windows requires return_densities=True")
    if band_sink is not None and retain_psi_out is not None:
        raise ValueError("band_sink and retain_psi_out exclude each other")
    if valence_window is not None:
        if valence_density_out is None:
            raise ValueError("valence_window requires valence_density_out")
        val_range = _validated_range(
            valence_window, int(wfn.nbands), "valence_window")
    else:
        val_range = None
    left_range = _validated_range(
        band_range_left, int(wfn.nbands), "band_range_left")
    right_range = _validated_range(
        band_range_right, int(wfn.nbands), "band_range_right")
    if density_windows is not None:
        if len(density_windows) != 2:
            raise ValueError(
                "density_windows must be a pair of (left, right) band ranges")
        rho_left_range = _validated_range(
            density_windows[0], int(wfn.nbands), "density_windows[0]")
        rho_right_range = _validated_range(
            density_windows[1], int(wfn.nbands), "density_windows[1]")
    elif return_densities:
        rho_left_range, rho_right_range = left_range, right_range
    else:
        rho_left_range = rho_right_range = None

    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    n_grid = int(np.prod(fft_grid))
    cell_volume = float(wfn.cell_volume)
    if not np.isfinite(cell_volume) or cell_volume <= 0.0:
        raise ValueError(
            f"WFN cell volume must be finite and positive, got {cell_volume}")
    ns = 4 if mode == "transverse" else int(wfn.nspinor)

    parents_used, star_plan, _ = _quadrature_tables(wfn, sym)

    _, world = process_rank_world()
    if world > 1 and dist_mesh is None:
        raise ValueError(
            "build_feature_metric_diagonal requires dist_mesh at P>1 so the "
            f"wavefunction sweep is partitioned rather than repeated on {world} "
            "processes")
    mesh = single_device_mesh() if dist_mesh is None else dist_mesh

    # Full-BZ member weight of each parent under each distinct symmetry row.
    sym_rows = np.unique(np.concatenate(
        [star_plan[int(p)][0] for p in parents_used]))
    row_slot = {int(row): i for i, row in enumerate(sym_rows)}
    row_weights = np.zeros((parents_used.size, sym_rows.size), np.float64)
    for i, parent in enumerate(parents_used):
        for row, weight in zip(*star_plan[int(parent)]):
            row_weights[i, row_slot[int(row)]] += float(weight)

    metric_windows = ((left_range,) if left_range == right_range
                      else (left_range, right_range))
    rho_windows = (() if not return_densities else
                   ((rho_left_range,) if rho_left_range == rho_right_range
                    else (rho_left_range, rho_right_range)))
    extra_rho_windows: list[tuple[int, int]] = []
    rho_sources: list[tuple[str, int]] = []
    for rw in rho_windows:
        if rw in metric_windows:
            rho_sources.append(("metric", metric_windows.index(rw)))
        else:
            rho_sources.append(("scalar", len(extra_rho_windows)))
            extra_rho_windows.append(rw)
    val_source: tuple[str, int] | None = None
    if val_range is not None:
        if val_range in metric_windows:
            val_source = ("metric", metric_windows.index(val_range))
        elif val_range in extra_rho_windows:
            val_source = ("scalar", extra_rho_windows.index(val_range))
        else:
            val_source = ("scalar", len(extra_rho_windows))
            extra_rho_windows.append(val_range)
    extra_rho_tuple = tuple(extra_rho_windows)

    sk_unocc_cfg: tuple[int, int, int, int] | None = None
    sketched_m_slots: frozenset[int] = frozenset()
    sketched_s_slots: frozenset[int] = frozenset()
    if sketch_unoccupied is not None and band_sink is not None:
        u_lo, u_hi, r_lo, r_hi = (int(v) for v in sketch_unoccupied)
        if (0 <= u_lo < u_hi <= int(wfn.nbands)
                and 0 <= r_lo < r_hi <= int(getattr(band_sink, "n_rows", 0))
                and (r_hi - r_lo) < (u_hi - u_lo)
                and u_lo >= int(getattr(band_sink, "band0", 0))
                and u_hi <= int(getattr(band_sink, "band0", 0)) + int(getattr(band_sink, "n_band", 0))
                and (val_range is None or val_range[1] <= u_lo or val_range[0] >= u_hi)):
            cand_m = frozenset(i for i, (a, b) in enumerate(metric_windows)
                               if a <= u_lo and u_hi <= b)
            cand_s = frozenset(i for i, (a, b) in enumerate(extra_rho_tuple)
                               if a <= u_lo and u_hi <= b)
            if cand_m or cand_s:
                sk_unocc_cfg = (u_lo, u_hi, r_lo, r_hi)
                sketched_m_slots = cand_m
                sketched_s_slots = cand_s

    edge_pts = {b for w in (*metric_windows, *extra_rho_tuple) for b in w}
    if sk_unocc_cfg is not None:
        edge_pts.add(sk_unocc_cfg[0])
        edge_pts.add(sk_unocc_cfg[1])
    edges = sorted(edge_pts)
    segments = []
    for s0, s1 in zip(edges[:-1], edges[1:]):
        m_slots = tuple(i for i, (a, b) in enumerate(metric_windows)
                        if a <= s0 and s1 <= b)
        s_slots = tuple(i for i, (a, b) in enumerate(extra_rho_tuple)
                        if a <= s0 and s1 <= b)
        if m_slots or s_slots:
            segments.append((s0, s1, m_slots, s_slots))

    union_lo = edges[0]
    union_hi = edges[-1]
    cached_room = _lx_mem.room_or_none(bucketed=False)
    room_arg = -1 if cached_room is None else cached_room
    k_chunk, band_chunk, budget = _metric_chunk_plan(
        n_parents=int(parents_used.size), n_bands=union_hi - union_lo,
        n_band_shards=int(mesh.devices.size), ns=ns,
        ngkmax=int(wfn.ngkmax), n_grid=n_grid,
        n_windows=len(metric_windows),
        n_scalar_windows=len(extra_rho_tuple),
        room_bytes=cached_room)
    log.debug(
        f"  {mode} metric plan: {len(parents_used)} parent(s) in "
        f"chunks of {k_chunk}, bands [{union_lo},{union_hi}) in chunks "
        f"of {band_chunk} over {int(mesh.devices.size)} band shard(s); "
        f"{len(metric_windows)} density matrix window(s), "
        f"{len(extra_rho_tuple)} extra scalar window(s), "
        f"{len(segments)} disjoint segment(s), "
        f"{sym_rows.size} symmetry row(s); budget "
        f"{budget / 2**30:.2f} GiB/rank")

    # The transverse metric samples the current channel, on its carrier.
    from common.four_current_model import resolve_four_current_representation
    current_lift = resolve_four_current_representation(
        mode == "transverse", None).current_lift
    t0 = time.perf_counter()
    contiguous_segs = (
        bool(segments)
        and segments[0][0] == union_lo
        and segments[-1][1] == union_hi
        and all(a[1] == b[0] for a, b in zip(segments[:-1], segments[1:]))
    )
    per_proc_bytes = (int(parents_used.size) * (union_hi - union_lo) * int(ns)
                      * int(wfn.ngkmax) * 16) // max(1, int(world))
    want_stash = retain_psi_out is not None and contiguous_segs
    stash_cap = _psi_stash_cap_bytes() if want_stash else 0.0
    do_stash = want_stash and (per_proc_bytes <= stash_cap)
    if want_stash and not do_stash:
        log.info(
            "sampling_metric: skipping host psi stash for --refine reuse "
            "(%.2f GiB/rank > cap %.2f GiB/rank)",
            per_proc_bytes / float(1 << 30),
            stash_cap / float(1 << 30),
        )
    stash_chunks: list = []
    stash_shards: dict = {}
    band_subchunks = [
        (lo, min(lo + band_chunk, s1), m_slots, s_slots)
        for s0, s1, m_slots, s_slots in segments
        for lo in range(s0, s1, band_chunk)
    ]
    n_band_shards = int(mesh.devices.size)
    max_subchunk_nb = max((hi - lo for lo, hi, _, _ in band_subchunks), default=1)
    uniform_nb = padded_axis(
        max_subchunk_nb, n_band_shards, name="sampling_metric.band").carrier
    rep_sharding = NamedSharding(mesh, P())
    can_prefetch = (
        len(band_subchunks) > 1
        and "load" not in getattr(wfn, "__dict__", {})
        and hasattr(wfn, "open_contig_band_prefetch")
    )
    row_fields = jnp.zeros((sym_rows.size, n_grid), dtype=jnp.float64)
    rho_rows = [jnp.zeros((sym_rows.size, n_grid), dtype=jnp.float64)
                for _ in rho_windows]
    val_row_field = (jnp.zeros((sym_rows.size, n_grid), dtype=jnp.float64)
                     if val_source is not None else None)
    n_k_chunks = (int(parents_used.size) + k_chunk - 1) // k_chunk
    from common.progress import LoopProgress
    _metric_prog = LoopProgress(
        n_k_chunks,
        title=f"feature-metric WFN sweep ({mode})",
        item_name="k-chunk",
        max_updates=10,
        quiet_single=True,
    ).start()
    for c0 in range(0, parents_used.size, k_chunk):
        chunk = tuple(int(p) for p in parents_used[c0:c0 + k_chunk])
        k_spec = IBZRows(chunk)
        box_index = wfn.box_index(k=k_spec, cache=False)
        bidx_j = device_put_process_local(
            np.asarray(box_index, dtype=np.int32), rep_sharding)
        sphere_tx = SphereBoxPlan.from_box_index(box_index, fft_grid)
        w_j = device_put_process_local(
            np.ones(len(chunk), dtype=np.float64), rep_sharding)
        metric_density = [None] * len(metric_windows)
        scalar_density = [None] * len(extra_rho_tuple)
        if band_sink is not None:
            with timing.section("metric.band_sink"):
                band_sink.begin(chunk)
        use_sketch_unocc = (
            sk_unocc_cfg is not None
            and band_sink is not None
            and getattr(band_sink, "declined", None) is None
        )
        chunk_host_bytes = (
            len(chunk) * uniform_nb * int(wfn.nspinor) * int(wfn.ngkmax) * 16
        ) // max(1, int(world))
        prefetch = (
            wfn.open_contig_band_prefetch(
                k=k_spec,
                sharding=band_sphere_spec(),
                bispinor=(mode == "transverse"),
                bispinor_lift=current_lift,
            )
            if (can_prefetch and chunk_host_bytes <= (512 << 20))
            else None
        )
        try:
            next_tok = (
                prefetch.submit(
                    band_subchunks[0][0], band_subchunks[0][1],
                    pad_to=uniform_nb,
                )
                if prefetch is not None else None
            )
            for idx, (lo, hi, m_slots, s_slots) in enumerate(band_subchunks):
                with timing.section("metric.load"):
                    if prefetch is not None:
                        psi_g = prefetch.get(next_tok)
                        if idx + 1 < len(band_subchunks):
                            nxt_lo, nxt_hi = band_subchunks[idx + 1][0], band_subchunks[idx + 1][1]
                            next_tok = prefetch.submit(
                                nxt_lo, nxt_hi, pad_to=uniform_nb)
                        else:
                            next_tok = None
                    else:
                        load_kw = dict(
                            bands=(lo, hi), k=k_spec,
                            sharding=band_sphere_spec(),
                            bispinor=(mode == "transverse"),
                            bispinor_lift=current_lift,
                        )
                        if (hi - lo) < uniform_nb:
                            load_kw["pad_to"] = uniform_nb
                        psi_g = wfn.load(**load_kw)
                if band_sink is not None:
                    with timing.section("metric.band_sink"):
                        band_sink.add(lo, hi, psi_g)
                if do_stash:
                    b_slices = []
                    parts = []
                    for sh in psi_g.addressable_shards:
                        idx_b = sh.index[1]
                        bs = 0 if idx_b.start is None else int(idx_b.start)
                        be = int(psi_g.shape[1]) if idx_b.stop is None else int(idx_b.stop)
                        b_slices.append((bs, be))
                        parts.append(np.array(sh.data, dtype=np.complex128, copy=True))
                    stash_chunks.append((c0, c0 + len(chunk), lo, hi, tuple(b_slices), int(psi_g.shape[1])))
                    stash_shards[(c0, lo)] = parts
                if (use_sketch_unocc
                        and sk_unocc_cfg[0] <= lo and hi <= sk_unocc_cfg[1]):
                    m_slots_use = tuple(s for s in m_slots if s not in sketched_m_slots)
                    s_slots_use = tuple(s for s in s_slots if s not in sketched_s_slots)
                else:
                    m_slots_use = m_slots
                    s_slots_use = s_slots
                if m_slots_use or s_slots_use:
                    need_matrix = bool(m_slots_use) and (ns > 1)
                    nb_cur = int(psi_g.shape[1])
                    occ_cur = np.zeros((len(chunk), nb_cur), dtype=np.float64)
                    occ_cur[:, :hi - lo] = 1.0
                    psi_metric = psi_g[:, :, :2, :] if (not m_slots_use and ns == 4) else psi_g
                    try:
                        part = rho_from_wfns_local(
                            psi_metric, occ_cur, w_j,
                            mesh=mesh, box_index=box_index, box_index_dev=bidx_j,
                            sphere_tx=sphere_tx, fft_grid=fft_grid,
                            cell_volume=cell_volume, spin_degeneracy=1.0,
                            return_spin_density_matrix=need_matrix,
                            per_k=True, memory_budget_bytes=budget,
                            room_bytes=room_arg)
                    finally:
                        if psi_metric is not psi_g and isinstance(psi_metric, jax.Array) and not psi_metric.is_deleted():
                            psi_metric.delete()
                        del psi_metric
                    if m_slots_use:
                        _add_to_slots(metric_density, m_slots_use, part)
                        if s_slots_use:
                            scalar_part = (
                                _spin_trace(part) if ns > 1 else jnp.copy(part)
                            )
                            _add_to_slots(scalar_density, s_slots_use, scalar_part)
                            del scalar_part
                    else:
                        _add_to_slots(scalar_density, s_slots_use, part)
                    del part
                # Drop this Python reference without deleting buffers owned by accumulators.
                del psi_g
        finally:
            if prefetch is not None:
                prefetch.close()
        if band_sink is not None:
            with timing.section("metric.band_sink"):
                band_sink.end()
        if use_sketch_unocc:
            _, _, r_lo, r_hi = sk_unocc_cfg
            m_sk = tuple(sorted(sketched_m_slots))
            s_sk = tuple(sorted(sketched_s_slots))
            need_matrix_sk = bool(m_sk) and (ns > 1)
            for r_s in range(r_lo, r_hi, uniform_nb):
                r_e = min(r_s + uniform_nb, r_hi)
                psi_sk = band_sink.chunk_rows_band_sharded(
                    chunk, r_s, r_e, pad_to=uniform_nb)
                if psi_sk is None:
                    raise RuntimeError(
                        "sampling_metric: sketched unoccupied band extraction "
                        f"failed for rows [{r_s}, {r_e}); band_sink.declined="
                        f"{getattr(band_sink, 'declined', None)!r}"
                    )
                nb_sk = int(psi_sk.shape[1])
                occ_sk = np.zeros((len(chunk), nb_sk), dtype=np.float64)
                occ_sk[:, :r_e - r_s] = 1.0
                psi_sk_use = psi_sk[:, :, :2, :] if (not m_sk and ns == 4) else psi_sk
                try:
                    part_sk = rho_from_wfns_local(
                        psi_sk_use, occ_sk, w_j,
                        mesh=mesh, box_index=box_index, box_index_dev=bidx_j,
                        sphere_tx=sphere_tx, fft_grid=fft_grid,
                        cell_volume=cell_volume, spin_degeneracy=1.0,
                        return_spin_density_matrix=need_matrix_sk,
                        per_k=True, memory_budget_bytes=budget,
                        room_bytes=room_arg)
                finally:
                    if psi_sk_use is not psi_sk and isinstance(psi_sk_use, jax.Array) and not psi_sk_use.is_deleted():
                        psi_sk_use.delete()
                    del psi_sk_use
                if m_sk:
                    _add_to_slots(metric_density, m_sk, part_sk)
                    if s_sk:
                        scalar_sk = (
                            _spin_trace(part_sk) if ns > 1 else jnp.copy(part_sk)
                        )
                        _add_to_slots(scalar_density, s_sk, scalar_sk)
                        del scalar_sk
                else:
                    _add_to_slots(scalar_density, s_sk, part_sk)
                del part_sk, psi_sk
        # ONE ordered_psum per k-chunk per active window (deferred from subchunks).
        for i in range(len(metric_density)):
            reduced = reduce_local_density(metric_density[i], mesh=mesh)
            metric_density[i] = (
                reduced[:, None, None].astype(jnp.complex128)
                if ns == 1 else reduced
            )
        for i in range(len(scalar_density)):
            scalar_density[i] = reduce_local_density(scalar_density[i], mesh=mesh)
        del bidx_j, w_j
        chunk_weights = jnp.asarray(row_weights[c0:c0 + k_chunk])
        for w, (kind, slot) in enumerate(rho_sources):
            if kind == "metric":
                rho_rows[w] = _accumulate_density_rows(
                    rho_rows[w], metric_density[slot], chunk_weights)
            else:
                rho_rows[w] = _accumulate_scalar_density_rows(
                    rho_rows[w], scalar_density[slot], chunk_weights)
        if val_source is not None:
            vkind, vslot = val_source
            if vkind == "metric":
                val_row_field = _accumulate_density_rows(
                    val_row_field, metric_density[vslot], chunk_weights)
            else:
                val_row_field = _accumulate_scalar_density_rows(
                    val_row_field, scalar_density[vslot], chunk_weights)
        row_fields = _accumulate_metric_rows(
            row_fields, metric_density[0], metric_density[-1],
            chunk_weights, mode=mode)
        del metric_density, scalar_density
        if verbose:
            log.debug(
                f"    [{mode} metric] {c0 + len(chunk)}/{len(parents_used)} "
                f"parents after {time.perf_counter() - t0:.1f}s")
        _metric_prog.step()
    _metric_prog.finish()

    metric_dev = jnp.zeros(n_grid, dtype=jnp.float64)
    rho_dev = [jnp.zeros(n_grid, dtype=jnp.float64) for _ in rho_rows]
    val_dev = (jnp.zeros(n_grid, dtype=jnp.float64)
               if val_row_field is not None else None)
    for slot, row in enumerate(sym_rows):
        pullback = sym.fft_grid_pullback(
            np.asarray([int(row)], dtype=np.int32), fft_grid,
            validate=True, cache=False)
        if pullback.shape != (1, n_grid):
            raise ValueError(
                "symmetry-service FFT-grid pullback has the wrong "
                f"shape: {pullback.shape} != {(1, n_grid)}")
        index = jnp.asarray(pullback[0], dtype=jnp.int32)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        metric_dev = _accumulate_grid_pullback(
            metric_dev, row_fields[slot], index, one)
        for w in range(len(rho_dev)):
            rho_dev[w] = _accumulate_grid_pullback(
                rho_dev[w], rho_rows[w][slot], index, one)
        if val_dev is not None:
            val_dev = _accumulate_grid_pullback(
                val_dev, val_row_field[slot], index, one)
        del pullback, index
    if val_dev is not None:
        valence_density_out["rho"] = np.maximum(
            np.asarray(gather_to_host(val_dev), dtype=np.float64), 0.0
        ).reshape(fft_grid)
    metric = np.asarray(gather_to_host(metric_dev),
                        dtype=np.float64).reshape(fft_grid)
    scale = float(np.max(np.abs(metric)))
    negative_tolerance = 256.0 * np.finfo(np.float64).eps * scale
    minimum = float(np.min(metric))
    if minimum < -negative_tolerance:
        raise FloatingPointError(
            f"{mode} feature-Gram diagonal is not PSD: min={minimum:.6e}, "
            f"relative={minimum / (scale or 1.0):.6e}")
    metric = np.maximum(metric, 0.0)
    if verbose:
        model = ("identity charge vertex" if mode == "charge" else
                 NO_PAIR_DIRAC_CURRENT_MODEL)
        log.debug(
            f"  {mode} feature-Gram diagonal ({model}, left={left_range}, "
            f"right={right_range}, unit band weights, {len(parents_used)} "
            f"parents over {int(mesh.devices.size)} band shard(s), "
            f"{sym_rows.size} pullback row(s)) built in "
            f"{time.perf_counter() - t0:.2f}s")
    if do_stash:
        retain_psi_out.clear()
        retain_psi_out.update(
            parents=np.asarray(parents_used, dtype=np.int64),
            union_lo=int(union_lo), union_hi=int(union_hi),
            nspinor=int(ns), ngkmax=int(wfn.ngkmax),
            chunks=stash_chunks, shards=stash_shards,
        )
    if not return_densities:
        return metric
    rho = [np.maximum(np.asarray(gather_to_host(field), dtype=np.float64), 0.0)
           .reshape(fft_grid) for field in rho_dev]
    return metric, (rho[0], rho[-1])


__all__ = [
    "build_feature_metric_diagonal",
    "full_k_quadrature_weights",
]
