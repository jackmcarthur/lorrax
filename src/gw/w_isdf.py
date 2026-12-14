"""Screen charge and current response with typed parent transport and q-IBZ operators."""
from ffi import _services
_services.ensure_on_path()
from distrib_la import mesh_key as _mesh_key
import math
import sys
import time
import weakref
from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import numpy as np

from common import jax_profile, timing
from common.log import get_logger, message

log = get_logger(__name__)

from common.bispinor_init import NO_PAIR_DIRAC_CURRENT_MODEL
from common.collectives import (
    PINNED_BURST_FLUSH_BYTES,
    device_put_process_local,
    device_put_process_local_cached,
    device_put_process_tiles,
)
from common.jax_compile_cache import ensure_jax_compile_cache
from runtime.padding import (
    authenticate_padded_axis,
    padded_mu_axis,
    solve_at_logical,
)
from .efermi import band_in_occupation_window
from .minimax_screening import MinimaxNodes
from .subtile_stream import _COMPILED, _STREAM_KERNELS, _STREAM_PROGRAMS


# ============================================================================
# Cache and sharding registry
# ============================================================================

_chi_minimax_kernel_cache: dict = {}
_w_solve_cache: dict = {}

# The MPA metal near-origin sample streams one ordered band-pair tile at a
# time.  Width 8 left production Bi executing 529 tiny scan steps per q row.
# Width 32 reduces that to 36 steps for its 184-band physical window; the
# documented transient is 5.8 GiB/rank on the P36 geometry, well below an
# 80 GiB A100.  A compile-time performance choice, not a physics/input dial.
_FRACTIONAL_PAIR_TILE = 32


def _complete_static_vertex_orientations(forward_R, reverse_R=None):
    """Return both ordered Hermitian-vertex orientations in R space; see docs/theory/bispinor-gw.md#dyson."""
    if reverse_R is None:
        # Preserve the incumbent scalar graph and arithmetic order exactly.
        return forward_R + jnp.conj(forward_R)
    return forward_R + jnp.conj(jnp.swapaxes(reverse_R, -1, -2))


def _normalize_selected_q(selected_q, nk: int, *, caller: str) -> tuple[int, ...] | None:
    """Validate and canonicalize an optional 1D flat-q index list as a hashable int tuple."""
    if selected_q is None:
        return None
    arr = np.asarray(jax.device_get(selected_q), dtype=np.int64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(
            f"{caller}: selected_q must be a non-empty 1D index sequence; got shape {arr.shape}.")
    nk = int(nk)
    if np.any(arr < 0) or np.any(arr >= nk):
        raise ValueError(f"{caller}: selected_q entries must lie in [0, {nk}).")
    return tuple(int(v) for v in arr)


def _validate_q_neg_involution(q_neg_index, nq: int, *, caller: str) -> np.ndarray:
    """Validate that ``q_neg_index`` is an involution over ``[0, nq)`` and return host int32."""
    q_neg = np.asarray(jax.device_get(q_neg_index))
    nq = int(nq)
    if (q_neg.shape != (nq,)
            or np.any(q_neg < 0) or np.any(q_neg >= nq)
            or not np.array_equal(q_neg[q_neg], np.arange(nq))):
        raise ValueError(
            f"{caller}: q_neg_index must be an involution over the full "
            f"flat-q axis [0, {nq}); got shape {q_neg.shape}.")
    return np.asarray(q_neg, dtype=np.int32)


# ============================================================================
# χ₀ kernel — minimax quadrature
# ============================================================================

def _get_chi_minimax_kernel(mesh_xy: Mesh, kgrid: tuple[int, int, int],
                            n_out: int = 1, *,
                            complex_contour: bool = False,
                            layout: str = "face", face_shape=None,
                            right_face_shape=None,
                            vertex_pairs=None,
                            k_unfold_plan=None,
                            occupations: str = "step",
                            ordered: bool = False,
                            real_times: bool = False,
                            sum_layout: str = "face",
                            selected_q=None,
                            q_neg_idx=None,
                            left_is_nmu: bool = False):
    """Build the face or parent imaginary-time response with vertices applied after unfold.

    ``sum_layout`` selects the prepared Green operands of the ordinary parent
    kernel; :func:`subtile_stream.prepare_green_operands` owns their placement.
    It does not alter vertex or finite-temperature kernels.

    ``real_times``: every node time is real (the parent kernel then reads a
    complex contour's antiunitary partner as conj(G) on the load).

    ``occupations="step"`` is the zero-temperature gapped response (masked
    valence/conduction Green pair, references vmax/cmin); ``"fermi_dirac"``
    is the finite-temperature Matsubara response (Green pair weighted by the
    KMS-bounded factors at inverse temperature beta), of which the step case
    is the beta -> infinity limit.  ``ordered`` (Fermi-Dirac only) returns
    the physical orientation ``FT_q[chi]``.
    """
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    n_out = int(n_out)
    # ffi_dial_key(): the factories below read their FFI dials at FACTORY
    # time, so the dials are part of this cache key (``ffi.ffi_dial_key``).
    from ffi import ffi_dial_key
    from common.fft_helpers import kconv_backend
    complex_contour = bool(complex_contour)
    if layout not in ("face", "axis"):
        raise ValueError(
            f"_get_chi_minimax_kernel: layout must be 'face', "
            f"got {layout!r}")
    vertex_classes = None
    if vertex_pairs is not None:
        vertex_pairs = tuple(tuple(int(v) for v in pair) for pair in vertex_pairs)
        if not vertex_pairs or any(len(pair) != 2 or any(v not in range(4) for v in pair)
                                   for pair in vertex_pairs):
            raise ValueError("vertex_pairs must name nonempty Lorentz pairs in 0..3.")
        vertex_classes = tuple(tuple(v == 0 for v in pair) for pair in vertex_pairs)
        if len(set(vertex_classes)) != 1 or n_out != 1:
            raise ValueError("Vertex outputs must share one family pair and one static rule.")
    if occupations not in ("step", "fermi_dirac"):
        raise ValueError(
            f"_get_chi_minimax_kernel: occupations must be 'step' or 'fermi_dirac', got {occupations!r}")
    fermi_dirac = occupations == "fermi_dirac"
    if fermi_dirac and (complex_contour or vertex_pairs is not None):
        raise ValueError(
            "GATE chi0_matsubara_kernel_scope: got a Fermi-Dirac kernel with a complex "
            "contour or vertex pairs; want real Matsubara nodes and the charge vertex; "
            "why: the finite-temperature vertex columns are not gated yet")
    if bool(ordered) and not fermi_dirac:
        raise ValueError("_get_chi_minimax_kernel: ordered is a Fermi-Dirac kernel option")
    q_sel = _normalize_selected_q(selected_q, nk, caller="_get_chi_minimax_kernel")
    q_neg_sel = _normalize_selected_q(q_neg_idx, nk, caller="_get_chi_minimax_kernel")
    if q_neg_sel is not None:
        if not complex_contour:
            raise ValueError(
                "_get_chi_minimax_kernel: q_neg_idx requires complex_contour=True "
                "(real-contour kernels already complete both orientations in R-space).")
        expected_neg_len = nk if q_sel is None else len(q_sel)
        if len(q_neg_sel) != expected_neg_len:
            raise ValueError(
                f"_get_chi_minimax_kernel: q_neg_idx length {len(q_neg_sel)} != "
                f"expected {expected_neg_len}.")
    # The identity-vertex step response on a raw-parent plan reads the two parent
    # Greens straight into the chi0 pass (ffi.fft.make_kconv_chi_unfold, mathdx
    # mode 11): the unfold is the transform's load, the spin trace its Mid, and no
    # full-k Green exists; orbit-closed row passes bound both parent Greens.
    fused = (vertex_pairs is None and not fermi_dirac and face_shape is not None
             and right_face_shape is None and k_unfold_plan is not None
             and not isinstance(k_unfold_plan, tuple))
    eff_left_nmu = bool(left_is_nmu) and (not fused or sum_layout == "face")
    cache_key = (_mesh_key(mesh_xy), kgrid, ffi_dial_key(), kconv_backend(mesh_xy, kgrid), n_out,
                 complex_contour, layout, face_shape, right_face_shape,
                 vertex_classes, (tuple(id(p) for p in k_unfold_plan)
                               if isinstance(k_unfold_plan, tuple) else id(k_unfold_plan)),
                 fused, bool(real_times) and fused, sum_layout if fused else None,
                 q_sel, q_neg_sel, eff_left_nmu)
    if fermi_dirac:
        cache_key = cache_key + ("fermi_dirac", bool(ordered))
    if cache_key in _chi_minimax_kernel_cache:
        return _chi_minimax_kernel_cache[cache_key]

    if face_shape is None:
        raise ValueError(
            "_get_chi_minimax_kernel(layout='face') requires "
            "face_shape=(nk, nb_full, n_rmu, nspinor)")
    if fused:
        kernel = _get_chi_minimax_kernel_fused(
            mesh_xy, kgrid, nk, n_out, complex_contour, face_shape,
            k_unfold_plan=k_unfold_plan, layout=sum_layout, real_times=bool(real_times),
            selected_q=q_sel, q_neg_idx=q_neg_sel, left_is_nmu=eff_left_nmu)
    else:
        kernel = _get_chi_minimax_kernel_face(
            mesh_xy, kgrid, nk, n_out, complex_contour, face_shape,
            right_face_shape=right_face_shape,
            vertex_pairs=vertex_pairs,
            k_unfold_plan=k_unfold_plan, layout=layout,
            fermi_dirac=fermi_dirac, ordered=bool(ordered),
            selected_q=q_sel, q_neg_idx=q_neg_sel, left_is_nmu=eff_left_nmu)
    _chi_minimax_kernel_cache[cache_key] = kernel
    return kernel


#: The charge stream's mode-11 kconv call and its placed load tables per (mesh, grid,
#: plan): every q batch and output count of one run reads the same device tables.
_CHARGE_KCONV: dict = {}


def _charge_stream_kconv(mesh_xy, kgrid, plan):
    """``ffi.fft.make_kconv_chi_unfold`` on ``plan`` and its tables placed once.

    The stream passes the tables to its jit as arguments, so its program holds
    no table constants: baked, the global row/phase tables were ~0.57 GB of HLO
    literal per program at Fe 20^3 (8000 k, 1792 centroids), compiled into every
    direct, moment and retarded stream of the run.
    """
    return _charge_window_kconv(mesh_xy, kgrid, plan,
        int(plan.n_centroid_packed) // int(mesh_xy.shape["x"]))


def _charge_window_kconv(mesh_xy, kgrid, plan, rows, *, n_out=1, complete=False, cols=None):
    """The direct stream's mode-11 call on its ``(rows, cols)``-window and the plan's placed tables.

    One call serves every row/2D pass: its host tables give the window's shapes
    (``subtile_stream.window_tables`` or ``window_tables_2d``; the plan's own
    when one window holds every row and column), and each pass reads the placed
    tables cut to its window on the device (``window_load`` / ``window_load_2d``).
    Returns ``(kconv, arrays)``, the arrays a ``symmetry_maps.DeviceLoadTables``'s
    fields, cached per mesh, grid, plan, rows, cols, outputs/completion and backend.
    """
    from ffi import ffi_dial_key
    from common.fft_helpers import kconv_backend
    cols_key = None if cols is None else int(cols)
    key = (mesh_xy, plan, tuple(int(v) for v in kgrid), int(rows), cols_key,
           int(n_out), bool(complete), ffi_dial_key(), kconv_backend(mesh_xy, kgrid))
    hit = _CHARGE_KCONV.get(key)
    if hit is None:
        from common.fft_helpers import make_kconv_chi_unfold
        from .subtile_stream import window_tables, window_tables_2d
        base = plan.unfold_load_tables()
        side = int(mesh_xy.shape["x"])
        py = int(mesh_xy.shape["y"])
        ns = int(np.asarray(base.spin).shape[-1])
        local_rows = int(np.asarray(base.lsrc).shape[1]) // (side * ns)
        local_cols = int(np.asarray(base.rsrc).shape[1]) // (py * ns)
        cols_eff = local_cols if cols_key is None else cols_key
        if cols_eff < local_cols:
            shape = window_tables_2d(base, rows, cols_eff, side, py, ns)
        elif int(rows) == local_rows:
            shape = base
        else:
            shape = window_tables(base, rows, side, ns)
        kconv = make_kconv_chi_unfold(mesh_xy, kgrid, shape, n_out=n_out, complete=complete, norm="ortho")
        for held_key, (_, arrays) in _CHARGE_KCONV.items():
            if held_key[0] is mesh_xy and held_key[1] is plan:
                break
        else:
            from symmetry_maps import device_load_tables
            arrays = tuple(device_load_tables(base, mesh_xy))
        hit = kconv, arrays
        # Up to 4 (rows, cols, n_out, complete) variants for one active (mesh, plan)
        # share one set of placed tables; cross-plan turnover caps at 2 entries
        # so retired plans promptly release device tables.
        same_plan = all(k[0] is mesh_xy and k[1] is plan for k in _CHARGE_KCONV)
        if same_plan:
            while len(_CHARGE_KCONV) >= 4:
                _CHARGE_KCONV.pop(next(iter(_CHARGE_KCONV)))
        else:
            while len(_CHARGE_KCONV) >= 2:
                _CHARGE_KCONV.pop(next(iter(_CHARGE_KCONV)))
        _CHARGE_KCONV[key] = hit
        _release_evicted_programs()
    return hit


def charge_kconv_table_bytes():
    """Per-rank bytes of the tables held by the bounded charge operator cache.

    They stay on the devices between dispatches, outside any executable's
    buffers, so the response bank reserves them as a live stage.
    """
    seen, total = set(), 0
    for _, arrays in _CHARGE_KCONV.values():
        for a in arrays:
            if id(a) not in seen:
                seen.add(id(a))
                total += int(a.addressable_shards[0].data.nbytes)
    return total


_PASS_PLANS: dict = {}


def _direct_pass_plan(mesh_xy, kgrid, plan, *, n_rmu, ns, n_band, q_count, n_nodes):
    """The direct stream's row passes and node chunk (``gw.subtile_stream.plan_passes``).

    Per local row: the two parent Greens and their antiunitary partners
    ``16·n_parent·ns·(ν·ns)`` each, the kconv call's R-space output and its
    transform ``2·16·nk·ν``, the pass's ψ rows ``16·n_parent·ns·n_band``, and
    the chunk's kept rows ``2·16·chunk·q·ν``; per node on the whole tile,
    ``2·16·q·μ·ν``.  ``ν = n_rmu/p_y``, ``μ = n_rmu/p_x``.
    """
    from .greens_function_kernel import has_antiunitary_rows
    from .subtile_stream import plan_passes
    key = (mesh_xy, tuple(int(v) for v in kgrid), plan, int(n_rmu), int(ns), int(n_band),
           int(q_count), int(n_nodes))
    if key in _PASS_PLANS:
        return _PASS_PLANS[key]
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nk, n_parent = int(np.prod(kgrid)), int(plan.n_parent)
    nu, mu = int(n_rmu) // py, int(n_rmu) // px
    greens = 4 if has_antiunitary_rows(plan) else 2

    def row_bytes(chunk):
        return 16 * (greens * n_parent * ns * nu * ns + 2 * nk * nu
                     + n_parent * ns * int(n_band) + 2 * chunk * int(q_count) * nu)
    while len(_PASS_PLANS) >= 4:
        _PASS_PLANS.pop(next(iter(_PASS_PLANS)))
    _PASS_PLANS[key] = plan_passes(plan.unfold_load_tables(), mesh_xy, ns=ns, row_bytes=row_bytes,
                                   chunk_bytes=2 * 16 * int(q_count) * mu * nu, n_nodes=n_nodes)
    return _PASS_PLANS[key]


_PHOTON_PASS_PLANS: dict = {}


def photon_segments(plans):
    """``((family pair index, pass), ...)``: the four-current stream's segments in stream order."""
    return tuple((i, p) for i, plan in enumerate(plans) for p in range(len(plan.passes)))


def _photon_pass_plans(mesh_xy, kgrid, families, half_plans, *, n_band, q_count, n_nodes,
                       n_sets=2):
    """Per family pair, the four-current direct stream's row passes, node chunk and blocks.

    ``gw.subtile_stream.plan_passes`` on the pair's own kconv tables (its
    left family's orbit cuts, Dirac-half spin 2), from
    :data:`runtime.tiles.TILE_BYTES` and the shapes.  Per local row of the
    left family: the lower and upper quadrant Greens and their antiunitary
    partners ``16·n_parent·2·(ν·2)`` each, the kconv call's channel planes in R and
    one plane's transform ``16·(n_ch + 1)·nk·ν``, the pass's ψ rows
    ``16·n_parent·4·n_band``, and the chunk's kept rows
    ``n_sets·16·chunk·q·ν·n_ch`` (``n_sets`` rows per plane and node: two per
    Green pair); per node on the whole tile, ``n_sets·16·q·μ·ν·n_ch``.
    ``ν = c_R/p_y``, ``μ = c_L/p_x``.  The blocks place each channel plane
    ``(A, B)`` in the packed photon layout.
    """
    from .greens_function_kernel import has_antiunitary_rows
    from .photon_layout import FAMILY_PAIRS, family_channels
    from .subtile_stream import Block, plan_passes
    key = (mesh_xy, tuple(int(v) for v in kgrid), families, tuple(half_plans), int(n_band),
           int(q_count), int(n_nodes), int(n_sets))
    if key in _PHOTON_PASS_PLANS:
        return _PHOTON_PASS_PLANS[key]
    layout = families.packed_layout
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nk, n_parent = int(np.prod(kgrid)), int(families.n_parent)
    plans = []
    for L, R in FAMILY_PAIRS:
        keys = tuple((A, B) for A in family_channels(L) for B in family_channels(R))
        n_ch = len(keys)
        mu = layout.carrier_extent(keys[0][0]) // px
        nu = layout.carrier_extent(keys[0][1]) // py
        greens = 4 if has_antiunitary_rows(half_plans[L]) else 2

        def row_bytes(chunk, nu=nu, n_ch=n_ch, greens=greens):
            return 16 * (greens * n_parent * 2 * nu * 2 + (n_ch + 1) * nk * nu
                         + n_parent * 4 * int(n_band) + int(n_sets) * chunk * int(q_count) * nu * n_ch)
        blocks = tuple(Block(m0=layout.local_offset(A), n0=layout.local_offset(B),
                             extents=(layout.logical_extent(A), layout.carrier_extent(A) // px,
                                      layout.logical_extent(B), layout.carrier_extent(B) // py))
                       for A, B in keys)
        tables = half_plans[L].unfold_load_tables(
            right_plan=None if half_plans[R] is half_plans[L] else half_plans[R])
        plans.append(plan_passes(tables, mesh_xy, ns=2, row_bytes=row_bytes,
                                 chunk_bytes=int(n_sets) * 16 * int(q_count) * mu * nu * n_ch,
                                 n_nodes=n_nodes, blocks=blocks))
    while len(_PHOTON_PASS_PLANS) >= 4:
        _PHOTON_PASS_PLANS.pop(next(iter(_PHOTON_PASS_PLANS)))
    _PHOTON_PASS_PLANS[key] = tuple(plans)
    return _PHOTON_PASS_PLANS[key]


def _photon_chi_kconvs(mesh_xy, kgrid, half_plans, parity, rows):
    """Mode-11 vertex kconv calls of the four-current stream, one per family pair and lower quadrant.

    ``half_plans`` are the two families' Dirac-half plans and ``parity`` the
    per-full-k-row sign ``p`` of the bispinor action ``diag(U, pU)``
    (``CentroidKUnfoldPlan.dirac_halves``).  The lower Green's quadrant
    ``(h, g)`` meets the upper quadrant ``(h', g') = (h, g) ^ flip`` (a current
    vertex exchanges the halves).  Its tables carry the lower quadrant's sign
    ``p^(h+g)`` in the right phases; the upper quadrant's own sign differs
    by ``p`` when ``h+g`` and ``h'+g'`` differ in parity, and the kconv call applies
    that on the upper operand's load.  The vertices are the quadrant-local
    ``(perm, phase)`` of every channel pair of the family pair
    (``common.gamma_matrices.gamma_perm_phase_host``), so the kconv call forms
    ``sum_ab (J_A G^> J_B^dagger)_ab conj(G^<)_ab``.  ``rows`` (per family
    pair, its window's rows, :func:`_photon_pass_plans`): the kconv call is built on
    the window's shapes (``subtile_stream.window_tables``; the pair's own
    tables when one window holds every row) and every pass reads the pair's
    whole tables cut to its window on the device (``subtile_stream.window_load``).
    Returns ``{(pair, (h, g)): (kconv, keys, tables)}`` with the whole tables;
    quadrants share every table array they have in common
    (:func:`_place_photon_kconv_tables` places each once).
    """
    from common.gamma_matrices import gamma_perm_phase_host
    from common.fft_helpers import make_kconv_chi_vertex
    from .photon_layout import FAMILY_PAIRS, family_channels
    from .subtile_stream import window_tables
    p = np.asarray(parity, dtype=np.float64)
    kconvs = {}
    side = int(mesh_xy.shape["x"])
    for i_pair, pair in enumerate(FAMILY_PAIRS):
        L, R = pair
        local_rows = int(half_plans[L].n_centroid_packed) // side
        base = half_plans[L].unfold_load_tables(
            right_plan=None if half_plans[R] is half_plans[L] else half_plans[R])
        window = int(rows[i_pair])
        shape = base if window == local_rows else window_tables(base, window, side, 2)
        flip = tuple(int(f == 1) for f in pair)
        keys = tuple((A, B) for A in family_channels(L) for B in family_channels(R))
        odd_nph = np.asarray(base.nph) * p[:, None]
        for h in (0, 1):
            for g in (0, 1):
                hu, gu = h ^ flip[0], g ^ flip[1]
                sign_c = None if (h + g) % 2 == (hu + gu) % 2 else p

                def local(channel, first, other):
                    perm, phase = gamma_perm_phase_host(channel)
                    rows_ = [first + i for i in range(2)]
                    return (tuple(int(perm[a]) - 2 * other for a in rows_),
                            tuple(complex(phase[a]) for a in rows_))
                left = tuple(local(A, 2 * h, hu) for A in family_channels(L))
                right = tuple(local(B, 2 * g, gu) for B in family_channels(R))
                odd = (h + g) % 2 == 1
                full = base._replace(nph=odd_nph) if odd else base
                kconv = make_kconv_chi_vertex(mesh_xy, kgrid,
                                             shape._replace(nph=odd_nph) if odd else shape,
                                             left_vertices=left, right_vertices=right,
                                             sign_c=sign_c, norm="ortho")
                kconvs[(pair, (h, g))] = (kconv, keys, full)
    return kconvs


def _place_photon_kconv_tables(kconvs, mesh_xy):
    """Every distinct host table array of the kconv calls on the devices, once.

    The stream passes them to its jit as arguments, so its program holds no
    table constants: baked, each kconv call's global tables were HLO literals (6.9
    GB per rank at the Fe 20^3 P36-local shape, 32 kconv calls), and XLA's copies
    of them set the compile's host peak.  Each array is one argument, so the
    compiled argument bytes count it once.  Returns ``(index, arrays, specs,
    bytes_per_rank)``: ``index[kconv key]`` lists the positions in ``arrays``
    of that kconv call's ``symmetry_maps.DeviceLoadTables`` fields.
    """
    from symmetry_maps import DEVICE_LOAD_SPECS
    slot, arrays, specs, held = {}, [], [], []

    def put(a, spec):
        if id(a) not in slot:
            # The host array stays held beside its copy, so its id is not reused.
            slot[id(a)] = len(arrays)
            held.append(a)
            arrays.append(device_put_process_local(np.asarray(a), NamedSharding(mesh_xy, spec)))
            specs.append(spec)
        return slot[id(a)]

    index = {}
    for key, (_, _, t) in kconvs.items():
        host = (t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin,
                t.spin if t.spin_r is None else t.spin_r)
        index[key] = tuple(put(a, s) for a, s in zip(host, DEVICE_LOAD_SPECS))
    per_rank = sum(int(d.addressable_shards[0].data.nbytes) for d in arrays)
    return index, tuple(arrays), tuple(specs), per_rank


#: Placed kconv tables per (mesh, grid, half plans, passes): every q batch's
#: program of one run reads the same device tables.  Bounded; plans are
#: identity-keyed run objects (``CentroidKUnfoldPlan.dirac_halves``).
_PHOTON_KCONV: dict = {}


def _photon_stream_kconvs(mesh_xy, kgrid, half_plans, parity, rows):
    """:func:`_photon_chi_kconvs` and their placed tables, built once per run and window plan.

    Calls whose plans give the same windows share one set of kconv calls and tables.
    """
    rows = tuple(int(r) for r in rows)
    key = (mesh_xy, tuple(int(v) for v in kgrid), tuple(half_plans), rows)
    hit = _PHOTON_KCONV.get(key)
    if hit is None:
        from common import timing
        with timing.section('response.kconv_tables', announce=True):
            kconvs = _photon_chi_kconvs(mesh_xy, kgrid, half_plans, parity, rows)
            placed = _place_photon_kconv_tables(kconvs, mesh_xy)
        log.debug(f"  [response] four-current mode-11 kconv calls: {len(kconvs)} kconv calls, "
              f"{len(placed[1])} table arrays placed once, {placed[3] / 1e9:.3f} GB/rank")
        while len(_PHOTON_KCONV) >= 2:
            _PHOTON_KCONV.pop(next(iter(_PHOTON_KCONV)))
        hit = _PHOTON_KCONV[key] = (kconvs, placed[:3])
        _release_evicted_programs()
    return hit


def placed_kconv_tables_live(tail) -> bool:
    """Whether every placed kconv table a bound program reads (``tail``) is still held
    by a placed-table owner; an evicted plan's are not."""
    held = {id(a) for cache in (_CHARGE_KCONV, _PHOTON_KCONV) for value in cache.values()
            for a in jax.tree.leaves(value) if isinstance(a, jax.Array)}
    return all(id(a) in held for a in jax.tree.leaves(tail) if isinstance(a, jax.Array))


def _release_evicted_programs():
    """Retire cached programs and executables after their last table owner evicts.

    An already running compile or caller may still own its operands; this
    removes cache ownership, without cancelling work or deleting buffers.
    """
    for cache in (_chi_minimax_kernel_cache, _STREAM_KERNELS,
                  _CHI_SUBTILE_2D_KERNEL_CACHE, _CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE):
        for key in [k for k, kernel in cache.items()
                    if not placed_kconv_tables_live(getattr(kernel, "tail", ()))]:
            dead = cache.pop(key)
            _STREAM_PROGRAMS.pop(dead, None)
    for entry in [entry for entry in _COMPILED
                  if not placed_kconv_tables_live(getattr(entry[0], "tail", ()))]:
        del _COMPILED[entry]


class _BoundTail:
    """A jitted program with trailing operands bound (the placed kconv tables).

    ``lower`` / ``compile`` / the executable's call append them, so callers
    keep the program's public signature; every other attribute passes through.
    """

    def __init__(self, program, tail):
        self.program, self.tail = program, tuple(tail)

    def __call__(self, *args):
        return self.program(*args, *self.tail)

    def lower(self, *args):
        return _BoundTail(self.program.lower(*args, *self.tail), self.tail)

    def compile(self):
        return _BoundTail(self.program.compile(), self.tail)

    def __getattr__(self, name):
        return getattr(self.program, name)


def _contract_chi_vertices(Gv_R, Gc_R, operands, identities, complex_contour):
    """Contract Hermitian endpoint vertices and complete their ordered orientations."""
    forward, reverse = _contract_chi_orientations(Gv_R, Gc_R, operands, identities)
    return (forward if complex_contour else
            _complete_static_vertex_orientations(forward, reverse))


def _contract_chi_orientations(Gv_R, Gc_R, operands, identities):
    """Return the forward contraction and, for non-identity vertices, the reverse one (else ``None``).

    The Greens are centroid-major ``(R, mu, a, nu, b)``; the spin trace is
    elementwise in ``mu, nu``, so it reads that order directly (spin axes 2, 4).
    """
    from common.gamma_matrices import gamma_double_contract
    left_identity, right_identity = identities
    reverse = None
    if operands is None or (left_identity and right_identity):
        forward = jnp.einsum('Rmanb,Rmanb->Rmn', Gc_R, jnp.conj(Gv_R), optimize=True)
    else:
        perm_l, phase_l, perm_r, phase_r = operands
        forward = gamma_double_contract(
            jnp.conj(Gv_R), Gc_R,
            perm_L=None if left_identity else perm_l,
            phase_L=None if left_identity else phase_l,
            perm_R=None if right_identity else perm_r,
            phase_R=None if right_identity else jnp.conj(phase_r),
            spin_axes=(2, 4))
        # Swap the two endpoint pairs (mu, a) <-> (nu, b); the same
        # permutation as in the spin-major order.
        Gv_R_ba = jnp.transpose(Gv_R, (0, 3, 4, 1, 2))
        Gc_R_ba = jnp.transpose(Gc_R, (0, 3, 4, 1, 2))
        reverse = gamma_double_contract(
            jnp.conj(Gv_R_ba), Gc_R_ba,
            perm_L=None if right_identity else perm_r,
            phase_L=None if right_identity else jnp.conj(phase_r),
            perm_R=None if left_identity else perm_l,
            phase_R=None if left_identity else phase_l,
            spin_axes=(2, 4))
    return forward, reverse


def _get_chi_minimax_kernel_face(mesh_xy, kgrid, nk, n_out, complex_contour,
                                 face_shape, *, right_face_shape=None,
                                 vertex_pairs=None,
                                 k_unfold_plan=None, layout="face",
                                 fermi_dirac=False, ordered=False,
                                 selected_q=None, q_neg_idx=None,
                                 left_is_nmu=False):
    """Build the node Green pair (step masks or Fermi-Dirac KMS weights) and integrate both response orientations."""
    from common.fft_helpers import make_flat_k_fftn
    from distrib_la import gemm_plan
    from .wavefunction_bundle import (
        G_FFT7D_SPEC as _G_spec,
        G_FLATK_SPEC as _G_out_flatk,
        CHI_Q_SPEC as _chi_spec,
        CHI_R_SPEC as _chi_R_spec,
    )
    from .greens_function_kernel import build_G_tau
    from common.wfn_layout import psi_specs
    _psi_nmu_spec, _psi_mun_spec = psi_specs(layout)

    nk_shape, nb_full, n_rmu_left, ns = (int(v) for v in face_shape)
    if right_face_shape is None:
        right_face_shape = face_shape
    nk_right, nb_right, n_rmu_right, ns_right = (
        int(v) for v in right_face_shape)
    plans = (k_unfold_plan if isinstance(k_unfold_plan, tuple)
             else (k_unfold_plan, k_unfold_plan))
    left_plan, right_plan = plans
    expected_input_nk = nk if left_plan is None else left_plan.n_parent
    if (nk_shape, nk_right, nb_right, ns_right) != (
            expected_input_nk, expected_input_nk, nb_full, ns):
        raise ValueError("chi endpoints must share parent k, band and spin extents.")
    if any(p is not None and p.n_full != nk for p in plans):
        raise ValueError("chi parent plan full-k extent disagrees with kgrid.")
    if (left_plan is None) != (right_plan is None):
        raise ValueError("Both chi endpoints must carry parent plans together.")
    n_rmu_out_left, n_rmu_out_right = n_rmu_left, n_rmu_right
    paired = isinstance(k_unfold_plan, tuple)
    if paired and any(not np.array_equal(getattr(left_plan, name), getattr(right_plan, name))
                      for name in ("irr_idx", "sym_idx", "k_parent_frac", "spin_action_full")):
        raise ValueError("chi family plans disagree on the raw-parent k action.")

    _Gv_fftn        = make_flat_k_fftn(mesh_xy, kgrid, _G_spec,   norm='ortho')
    _Gc_fftn        = make_flat_k_fftn(mesh_xy, kgrid, _G_spec,   norm='ortho')
    _chi_fftn_local = make_flat_k_fftn(mesh_xy, kgrid, _chi_spec, norm='ortho')

    _rep0 = P()
    _rep1 = P(None)
    _rep2 = P(None, None)
    left_is_nmu = bool(left_is_nmu)
    _G_k_shard = NamedSharding(mesh_xy, _G_out_flatk)
    _chi_R_shard = NamedSharding(mesh_xy, _chi_R_spec)
    _psi_nmu_shard = NamedSharding(mesh_xy, _psi_nmu_spec)
    _psi_mun_shard = _psi_nmu_shard if left_is_nmu else NamedSharding(mesh_xy, _psi_mun_spec)

    # ONE planned GEMM, built here (eagerly, once) and shared by every Gv
    # and Gc build this kernel ever does — see distrib_la.gemm_plan's own
    # "hoist this call out of every per-k/per-tau loop" instruction.  The
    # active range lets each step Green contract only its own support
    # (valence for Gv, conduction for Gc) instead of the full band carrier
    # with zero phases, which spent twice the flops of the two supports.
    g_plan = gemm_plan(
        mesh_xy, m=n_rmu_left * ns, k=nb_full,
        n=n_rmu_right * ns, nq=expected_input_nk,
        dtype=jnp.complex128, layout=layout, enable_active_range=True)
    # Two centroid families (charge x current): the Green is contracted on
    # the raw parents and its endpoints transported by their own plans.
    right_green_plan = right_plan if paired and right_plan is not left_plan else None

    @partial(jax.jit,
             in_shardings=(_psi_mun_shard, _psi_nmu_shard,
                            NamedSharding(mesh_xy, _rep2),   # mask_v
                            NamedSharding(mesh_xy, _rep2),   # mask_c
                            NamedSharding(mesh_xy, _rep2),   # enk_full
                            NamedSharding(mesh_xy, _rep0),
                            NamedSharding(mesh_xy, _rep0),
                            NamedSharding(mesh_xy, _rep0)),
             out_shardings=(_G_k_shard, _G_k_shard))
    def _build_Gv_Gc(psi_mun_left, psi_nmu_right,
                    mask_v, mask_c, enk_full,
                    tau_scalar, vmax, cmin):
        t_c = jnp.conj(tau_scalar) if complex_contour else tau_scalar
        # The pair leaves conjugated; the unfold writes the conjugate in its
        # own gather pass (no second full-k copy after the spin rotation).
        Gv_k = jax.lax.with_sharding_constraint(
            build_G_tau(psi_mun_left, psi_nmu_right, enk_full,
                       -tau_scalar, e_ref=vmax,
                       mask=mask_v, layout=layout, gemm=g_plan,
                       k_unfold_plan=left_plan,
                       right_k_unfold_plan=right_green_plan,
                       trim_zero_bands=True, conjugate=True,
                       left_is_nmu=left_is_nmu),
            _G_k_shard)
        Gc_k = jax.lax.with_sharding_constraint(
            build_G_tau(psi_mun_left, psi_nmu_right, enk_full,
                       t_c, e_ref=cmin,
                       mask=mask_c, layout=layout, gemm=g_plan,
                       k_unfold_plan=left_plan,
                       right_k_unfold_plan=right_green_plan,
                       trim_zero_bands=True, conjugate=True,
                       left_is_nmu=left_is_nmu),
            _G_k_shard)
        return Gv_k, Gc_k

    @partial(jax.jit,
             in_shardings=(_psi_mun_shard, _psi_nmu_shard,
                            NamedSharding(mesh_xy, _rep2),   # enk
                            NamedSharding(mesh_xy, _rep2),   # live bands
                            NamedSharding(mesh_xy, _rep0),   # beta
                            NamedSharding(mesh_xy, _rep0),   # mu
                            NamedSharding(mesh_xy, _rep0)),  # tau
             out_shardings=(_G_k_shard, _G_k_shard))
    def _build_Gl_Gu(psi_mun_left, psi_nmu_right, enk, live, beta, mu, tau):
        """Finite-temperature pair: l = f e^{(e-mu)tau}, u = (1-f) e^{-(e-mu)tau}, both in (0, 1] by KMS.

        Evaluated in log form so neither factor overflows at any tau in [0, beta]:
        log u = -(e-mu) tau - log(1 + e^{-beta(e-mu)}), log l = (e-mu) tau - log(1 + e^{beta(e-mu)}).
        The pair product l_m u_n = f_m (1-f_n) e^{-(e_n-e_m) tau}.  The incumbent
        orientation conjugates both factors (the step pair's convention); the
        physical orientation keeps them and the finish permutes q to -q.
        """
        eps = enk - mu
        zero_t = jnp.zeros((), dtype=jnp.float64)
        factors = []
        for log_weight in (eps * tau - jnp.logaddexp(0.0, beta * eps),
                           -eps * tau - jnp.logaddexp(0.0, -beta * eps)):
            weight = jnp.where(live, jnp.exp(log_weight), 0.0)
            factors.append(jax.lax.with_sharding_constraint(
                build_G_tau(psi_mun_left, psi_nmu_right, enk, zero_t,
                            band_weight=weight, layout=layout, gemm=g_plan,
                            k_unfold_plan=left_plan,
                            right_k_unfold_plan=right_green_plan,
                            conjugate=not ordered,
                            left_is_nmu=left_is_nmu),
                _G_k_shard))
        return factors[0], factors[1]

    q_sel = _normalize_selected_q(selected_q, nk, caller="_get_chi_minimax_kernel_face")
    q_neg_sel = _normalize_selected_q(q_neg_idx, nk, caller="_get_chi_minimax_kernel_face")
    if q_neg_sel is not None:
        if not complex_contour:
            raise ValueError("_get_chi_minimax_kernel_face: q_neg_idx requires complex_contour=True.")
        expected_neg_len = nk if q_sel is None else len(q_sel)
        if len(q_neg_sel) != expected_neg_len:
            raise ValueError(
                f"_get_chi_minimax_kernel_face: q_neg_idx length {len(q_neg_sel)} != "
                f"expected {expected_neg_len}.")
    q_sel_np = None if q_sel is None else np.asarray(q_sel, dtype=np.int32)
    q_neg_sel_np = None if q_neg_sel is None else np.asarray(q_neg_sel, dtype=np.int32)

    negate_full_q = None
    if ordered:
        coords = np.unravel_index(np.arange(nk), tuple(kgrid))
        negate_full_q = jnp.asarray(np.ravel_multi_index(
            tuple((-c) % n for c, n in zip(coords, tuple(kgrid))), tuple(kgrid)))

    _nodes_shard = MinimaxNodes(
        t=NamedSharding(mesh_xy, _rep1),
        alpha=NamedSharding(mesh_xy, _rep1 if n_out == 1 else P()),
    )

    def _finish_chi(value):
        value = _chi_fftn_local(value)
        # Physical orientation on the full grid: the finished row q is the
        # transform's row -q (as the retarded stream's ordered finish).
        if negate_full_q is not None:
            value = jnp.take(value, negate_full_q, axis=0)
        if q_sel_np is not None:
            q_sel_arr = jnp.asarray(q_sel_np, dtype=jnp.int32)
            if q_neg_sel_np is not None:
                q_neg_arr = jnp.asarray(q_neg_sel_np, dtype=jnp.int32)
                return jnp.take(value, q_sel_arr, axis=0) + jnp.conj(jnp.take(value, q_neg_arr, axis=0))
            return jnp.take(value, q_sel_arr, axis=0)
        if q_neg_sel_np is not None:
            q_neg_arr = jnp.asarray(q_neg_sel_np, dtype=jnp.int32)
            return value + jnp.conj(jnp.take(value, q_neg_arr, axis=0))
        return value

    identities = ((True, True) if vertex_pairs is None else
                  tuple(v == 0 for v in vertex_pairs[0]))
    n_vertices = 1 if vertex_pairs is None else len(vertex_pairs)
    stack_shard = NamedSharding(mesh_xy, P(None, None, None, 'x', 'y'))

    def _integrate(nodes, psi_mun, psi_nmu, green_operands, vertex_operands):
        """One Green/FFT pair per node, shared by every vertex and every weight row.

        The accumulator is ``[n_out, n_vertices, nk, mu, mu]``: row ``o`` is
        weight vector ``o`` of ``nodes.alpha`` and column ``v`` is vertex pair
        ``v``.  Scalar charge response is the ``n_vertices = 1`` column.
        ``green_operands`` is ``(mask_v, mask_c, enk_full, vmax, cmin)`` for the
        step pair and ``(enk, live, beta, mu)`` for the Fermi-Dirac pair, whose
        rows accumulate ``W forward + conj(W) partner`` (the mirrored node
        beta - tau of the forward orientation is its conjugate partner).
        """
        zero = jax.lax.with_sharding_constraint(
            jnp.zeros((n_out, n_vertices, nk, n_rmu_out_left, n_rmu_out_right),
                      dtype=jnp.complex128), stack_shard)
        tables = (None if vertex_pairs is None else
                  tuple(jnp.stack(values) for values in zip(*vertex_operands)))
        alpha_rows = (nodes.alpha[:, None] if n_out == 1
                      else jnp.transpose(nodes.alpha))

        def _body(accumulators, xs):
            t_scalar, alpha_col = jax.lax.optimization_barrier(xs)
            tau_kernel = (t_scalar if complex_contour else
                          jnp.real(t_scalar).astype(jnp.float64))
            if fermi_dirac:
                Gv_k, Gc_k = _build_Gl_Gu(psi_mun, psi_nmu, *green_operands, tau_kernel)
            else:
                mask_v, mask_c, enk_full, vmax, cmin = green_operands
                Gv_k, Gc_k = _build_Gv_Gc(psi_mun, psi_nmu, mask_v, mask_c,
                                          enk_full, tau_kernel, vmax, cmin)
            Gv_R, Gc_R = _Gv_fftn(Gv_k), _Gc_fftn(Gc_k)

            idx_tbl = jax.lax.optimization_barrier(jnp.arange(n_vertices, dtype=jnp.int32))

            def vertex_step(acc, index):
                operands = None if tables is None else tuple(table[index] for table in tables)
                previous = jax.lax.dynamic_index_in_dim(acc, index, axis=1, keepdims=False)
                acc, index, previous, operands = jax.lax.optimization_barrier(
                    (acc, index, previous, operands))
                if fermi_dirac:
                    forward, reverse = _contract_chi_orientations(
                        Gv_R, Gc_R, operands, identities)
                    partner = (jnp.conj(forward) if reverse is None
                               else jnp.conj(jnp.swapaxes(reverse, -1, -2)))
                    forward = jax.lax.with_sharding_constraint(forward, _chi_R_shard)
                    partner = jax.lax.with_sharding_constraint(partner, _chi_R_shard)
                    value = (previous + alpha_col[:, None, None, None] * forward[None]
                             + jnp.conj(alpha_col)[:, None, None, None] * partner[None])
                    return jax.lax.dynamic_update_index_in_dim(acc, value, index, axis=1), None
                chi_tau = _contract_chi_vertices(
                    Gv_R, Gc_R, operands, identities, complex_contour)
                chi_tau = jax.lax.with_sharding_constraint(chi_tau, _chi_R_shard)
                value = previous + alpha_col[:, None, None, None] * chi_tau[None]
                return jax.lax.dynamic_update_index_in_dim(acc, value, index, axis=1), None

            return jax.lax.scan(vertex_step, accumulators, idx_tbl, unroll=1)[0], None

        final_R, _ = jax.lax.scan(
            _body, zero, (nodes.t, alpha_rows), unroll=1)
        return final_R

    _base_in = (_nodes_shard, _psi_mun_shard, _psi_nmu_shard,
                NamedSharding(mesh_xy, _rep2),
                NamedSharding(mesh_xy, _rep2),
                NamedSharding(mesh_xy, _rep2),
                NamedSharding(mesh_xy, _rep0),
                NamedSharding(mesh_xy, _rep0))

    from distrib_la import cuda_lhs_jit
    _jit = (partial(cuda_lhs_jit, mesh_xy) if layout == "face" else jax.jit)

    if vertex_pairs is not None:
        vertex_shard = tuple(tuple(NamedSharding(mesh_xy, P()) for _ in range(4))
                             for _ in vertex_pairs)

        @partial(_jit, in_shardings=(*_base_in, vertex_shard),
                 out_shardings=(_chi_R_shard,) * n_vertices)
        def minimax_tau_integrate_chi_vertex(
            nodes, psi_mun, psi_nmu, mask_v, mask_c, enk_full, vmax, cmin,
            vertex_operands,
        ):
            """Share each Green/FFT pair across the ordered vertices of one family class."""
            final_R = _integrate(nodes, psi_mun, psi_nmu,
                                 (mask_v, mask_c, enk_full, vmax, cmin), vertex_operands)
            return tuple(_finish_chi(final_R[0, index]) for index in range(n_vertices))
        return minimax_tau_integrate_chi_vertex

    if fermi_dirac:
        _fd_in = (_nodes_shard, _psi_mun_shard, _psi_nmu_shard,
                  NamedSharding(mesh_xy, _rep2), NamedSharding(mesh_xy, _rep2),
                  NamedSharding(mesh_xy, _rep0), NamedSharding(mesh_xy, _rep0))

        @partial(_jit, in_shardings=_fd_in,
                 out_shardings=tuple(_chi_R_shard for _ in range(n_out)))
        def matsubara_tau_integrate_chi(nodes, psi_mun, psi_nmu, enk, live, beta, mu):
            """chi(i nu_o) for every weight row o of one finite-temperature tau sweep."""
            final_R = _integrate(nodes, psi_mun, psi_nmu, (enk, live, beta, mu), (None,))
            return tuple(_finish_chi(final_R[index, 0]) for index in range(n_out))
        return matsubara_tau_integrate_chi

    if n_out >= 2:
        @partial(_jit, in_shardings=_base_in,
                 out_shardings=tuple(_chi_R_shard for _ in range(n_out)))
        def minimax_tau_integrate_chi_multi(
            nodes, psi_mun, psi_nmu, mask_v, mask_c, enk_full, vmax, cmin,
        ):
            final_R = _integrate(nodes, psi_mun, psi_nmu,
                                 (mask_v, mask_c, enk_full, vmax, cmin), (None,))
            return tuple(_finish_chi(final_R[index, 0]) for index in range(n_out))
        return minimax_tau_integrate_chi_multi

    @partial(_jit, in_shardings=_base_in, out_shardings=_chi_R_shard)
    def minimax_tau_integrate_chi(
        nodes, psi_mun, psi_nmu, mask_v, mask_c, enk_full, vmax, cmin,
    ):
        return _finish_chi(_integrate(
            nodes, psi_mun, psi_nmu, (mask_v, mask_c, enk_full, vmax, cmin),
            (None,))[0, 0])

    return minimax_tau_integrate_chi


def _get_chi_minimax_kernel_fused(mesh_xy, kgrid, nk, n_out, complex_contour,
                                  face_shape, *, k_unfold_plan, layout="face",
                                  real_times=False, selected_q=None, q_neg_idx=None,
                                  left_is_nmu=False):
    """χ_R = Στ ατ Tr[conj(Gc_R) Gv_R], on orbit-closed centroid-row windows.

    The original τ scan and its one final forward transform run inside each
    row pass. Only that pass's two parent Greens and χ_R exist; the result
    keeps its ``(q, μ_X, ν_Y)`` sharding. When ``selected_q`` is provided,
    ``acc0`` is allocated directly at ``(n_out, len(selected_q), μ, μ)`` and
    each row window selects its IBZ rows (and optionally completes
    ``F_q[q] + conj(F_q[-q])`` via ``q_neg_idx``) immediately after ``chi_fftn``,
    avoiding full-BZ ``(nk, μ, μ)`` materialization and downstream IBZ slicing.
    The typed load, Green builders and placement loop are the direct response
    stream's owners. Window sizes follow the fixed tile, never the memory budget
    or the node weights. Axis inputs are preformed by
    :func:`subtile_stream.green_operand_program`; face inputs borrow the
    canonical raw arrays, so the compiled consumer owns any right
    conjugation/layout workspace.
    """
    from common.fft_helpers import make_flat_k_fftn
    from distrib_la import gemm_plan
    from symmetry_maps import DeviceLoadTables
    from .greens_function_kernel import build_G_tau, chi0_kconv_scratch, uses_device_conj_b
    from .subtile_stream import (GREEN_ROWS_SPEC, plan_passes, stream_passes, window_load,
                                 window_mun_rows_from_nmu, window_rows, window_green_rows)
    from .wavefunction_bundle import CHI_Q_SPEC as _chi_spec, CHI_R_SPEC as _chi_R_spec

    q_sel = _normalize_selected_q(selected_q, nk, caller="_get_chi_minimax_kernel_fused")
    q_neg_sel = _normalize_selected_q(q_neg_idx, nk, caller="_get_chi_minimax_kernel_fused")
    if q_neg_sel is not None:
        if not complex_contour:
            raise ValueError("_get_chi_minimax_kernel_fused: q_neg_idx requires complex_contour=True.")
        expected_neg_len = nk if q_sel is None else len(q_sel)
        if len(q_neg_sel) != expected_neg_len:
            raise ValueError(
                f"_get_chi_minimax_kernel_fused: q_neg_idx length {len(q_neg_sel)} != "
                f"expected {expected_neg_len}.")
    n_q_out = nk if q_sel is None else len(q_sel)
    q_sel_np = None if q_sel is None else np.asarray(q_sel, dtype=np.int32)
    q_neg_sel_np = None if q_neg_sel is None else np.asarray(q_neg_sel, dtype=np.int32)

    left_is_nmu_face = bool(left_is_nmu) and layout == "face"
    psi_mun_spec = (GREEN_ROWS_SPEC if layout == "axis"
                    else (P(None, "x", None, "y") if left_is_nmu_face else P(None, None, "x", "y")))
    right_spec = P(None, None, "y") if layout == "axis" else P(None, "x", None, "y")
    nk_in, nb_full, n_rmu, ns = (int(v) for v in face_shape)
    if nk_in != k_unfold_plan.n_parent or k_unfold_plan.n_full != nk:
        raise ValueError("chi parent plan: face k extent or full-k extent disagrees with its plan.")
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nu = n_rmu // py
    anti = bool(np.any(np.asarray(k_unfold_plan.sym_idx) >= k_unfold_plan.n_sym_spatial))
    # Complex alpha on real τ (the ordered GN probe) still has real Green weights.
    real_t = real_times or not complex_contour
    greens = 4 if anti and not real_t else 2
    # Proposal: parent Greens, χ_R and its transform, and the window's ψ rows.
    # The actual executable and provider workspace are admitted before dispatch.
    row_bytes = 16 * (greens * nk_in * ns * ns * nu + 2 * n_out * nk * nu
                      + nk_in * ns * nb_full)
    plan = plan_passes(k_unfold_plan.unfold_load_tables(), mesh_xy, ns=ns,
                       row_bytes=lambda _: row_bytes, chunk_bytes=1, n_nodes=1)
    R = int(plan.rows)
    kconv, arrays = _charge_window_kconv(mesh_xy, kgrid, k_unfold_plan, R,
                                         n_out=n_out, complete=not complex_contour)
    chi_fftn = make_flat_k_fftn(mesh_xy, kgrid, _chi_spec, norm="ortho")
    chi_R_shard = NamedSharding(mesh_xy, _chi_R_spec)
    acc_shard = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    plane_shard = NamedSharding(mesh_xy, P(None, None, None, "x", "y"))
    rep0, rep1, rep2 = (NamedSharding(mesh_xy, s) for s in (P(), P(None), P(None, None)))
    use_conj_right = (layout == "axis" and uses_device_conj_b(mesh_xy))
    g_plan = gemm_plan(mesh_xy, m=px * R * ns, k=nb_full, n=n_rmu * ns, nq=nk_in,
                       dtype=jnp.complex128, layout=layout, enable_active_range=True,
                       warmup=False)
    nodes_shard = MinimaxNodes(t=rep1, alpha=rep1 if n_out == 1 else rep0)

    def integrate(nodes, psi_mun, right, mask_v, mask_c, enk_full, vmax, cmin, placed):
        acc0 = jax.lax.with_sharding_constraint(
            jnp.zeros((n_out, n_q_out, n_rmu, n_rmu), dtype=jnp.complex128), acc_shard)
        alpha_rows = nodes.alpha[:, None] if n_out == 1 else jnp.transpose(nodes.alpha)
        # Axis banks or borrowed canonical faces stay outside all rows and τ nodes.
        load = DeviceLoadTables(*placed)

        def prepare(window):
            if window is None:
                left = window_green_rows(psi_mun, mesh_xy) if layout == "axis" else psi_mun
                return left, load, {}, left_is_nmu_face
            s, lo, hi = window
            if layout == "axis":
                left = window_green_rows(psi_mun, mesh_xy, s, R)
            elif left_is_nmu_face:
                left = window_mun_rows_from_nmu(psi_mun, mesh_xy, s, R, input_layout="face")
            else:
                left = window_rows(psi_mun, mesh_xy, s, R, axis=2, spec=psi_mun_spec)
            return (left, window_load(load, mesh_xy, s, lo, hi, R, ns),
                    dict(live=jnp.stack([lo, hi]).astype(jnp.int32)), False)

        def integrated_rows(ops, _):
            left, pass_load, live, left_nmu_pass = ops
            zero = jax.lax.with_sharding_constraint(
                jnp.zeros((n_out, nk, px * R, n_rmu), jnp.complex128), acc_shard)

            def node(acc, xs):
                t_scalar, alpha_col = jax.lax.optimization_barrier(xs)
                tau = jnp.real(t_scalar).astype(jnp.float64) if real_t else t_scalar
                t_c = tau if real_t else jnp.conj(tau)
                green = lambda t, ref, mask: build_G_tau(
                    left, right if layout == "face" else None, enk_full, t,
                    e_ref=ref, mask=mask, layout=layout,
                    gemm=g_plan, k_unfold_plan=k_unfold_plan, trim_zero_bands=True,
                    unfold=False, real_weights=real_t, right=right if layout == "axis" else None,
                    conj_right=use_conj_right, left_is_nmu=left_nmu_pass)
                Gv = green(-tau, vmax, mask_v)
                Gc = green(t_c, cmin, mask_c)
                partners = () if Gv.conj_partner else (Gv.transpose, Gc.transpose)
                return kconv(acc, Gv.G, Gc.G, alpha_col.astype(jnp.complex128),
                             *partners, load=pass_load, **live), None

            acc, _ = jax.lax.scan(node, zero, (nodes.t, alpha_rows), unroll=1)
            q_sel_arr = None if q_sel_np is None else jnp.asarray(q_sel_np, dtype=jnp.int32)
            q_neg_sel_arr = None if q_neg_sel_np is None else jnp.asarray(q_neg_sel_np, dtype=jnp.int32)

            def finish_out(acc_o):
                value_o = chi_fftn(acc_o)
                if q_sel_arr is not None:
                    if q_neg_sel_arr is not None:
                        return (jnp.take(value_o, q_sel_arr, axis=0)
                                + jnp.conj(jnp.take(value_o, q_neg_sel_arr, axis=0)))
                    return jnp.take(value_o, q_sel_arr, axis=0)
                if q_neg_sel_arr is not None:
                    return value_o + jnp.conj(jnp.take(value_o, q_neg_sel_arr, axis=0))
                return value_o

            value = jnp.stack([finish_out(acc[o]) for o in range(n_out)])
            # One already-integrated row plane per output. The existing stream
            # placement writes these with the identity projection (one term).
            return jax.lax.with_sharding_constraint(value[None], plane_shard)

        identity = jnp.eye(n_out, dtype=jnp.complex128)[..., None]
        acc = stream_passes(acc0, mesh=mesh_xy, plan=plan, weights=identity,
                            count=jnp.int32(1), node_rows=integrated_rows, prepare=prepare)
        return tuple(acc[o] for o in range(n_out))

    in_shardings = (nodes_shard, NamedSharding(mesh_xy, psi_mun_spec),
                    NamedSharding(mesh_xy, right_spec), rep2, rep2, rep2, rep0, rep0,
                    tuple(a.sharding for a in arrays))
    from distrib_la import cuda_lhs_jit
    _fused_jit = (partial(cuda_lhs_jit, mesh_xy) if layout == "face" else jax.jit)
    if n_out >= 2:
        program = _fused_jit(integrate, in_shardings=in_shardings,
                             out_shardings=tuple(chi_R_shard for _ in range(n_out)))
    else:
        @partial(_fused_jit, in_shardings=in_shardings, out_shardings=chi_R_shard)
        def program(*args):
            return integrate(*args)[0]
    kernel = _BoundTail(program, (arrays,))
    kernel.native_scratch = chi0_kconv_scratch(kgrid=kgrid, n_parent=nk_in,
        n_rmu=px * R, n_right=n_rmu, ns=ns, mesh=mesh_xy)
    kernel.row_plan = plan
    kernel.R = int(R)
    return kernel


from .subtile_stream import SubTile2DGrid


@dataclass(frozen=True)
class ChiSubTile2DPlan(SubTile2DGrid):
    """Orbit-closed 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` plan for ``chi0``.

    Inherits the shared :class:`gw.subtile_stream.SubTile2DGrid` geometry and adds
    ``out_host_spill`` for streaming ``chi0`` output directly into ``QHostSpill``.
    """

    out_host_spill: bool = False


def _chi_row_bytes_for(*, nk: int, nk_in: int, nb_full: int, ns: int,
                       n_out: int, greens: int, nu: int) -> int:
    return 16 * (int(greens) * int(nk_in) * int(ns) * int(ns) * int(nu)
                 + 2 * int(n_out) * int(nk) * int(nu)
                 + int(nk_in) * int(ns) * int(nb_full))


def plan_chi_subtile_2d(
    *,
    mesh_xy: Mesh,
    kgrid: tuple[int, int, int],
    k_unfold_plan,
    face_shape: tuple[int, int, int, int],
    n_out: int,
    complex_contour: bool,
    real_times: bool,
    target_row_slabs: int,
    target_col_slabs: int = 1,
    out_host_spill: bool = False,
    row_cuts: tuple[int, ...] | list[int] | None = None,
    col_cuts: tuple[int, ...] | list[int] | None = None,
) -> ChiSubTile2DPlan | None:
    """Partition ``chi0``'s orbit-closed rows and columns into ``(N_mu, N_nu)`` uniform sub-tiles."""
    from dataclasses import fields as _dc_fields
    from .subtile_stream import build_subtile_2d_grid, orbit_cuts, plan_windows

    kgrid = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid))
    nk_in, nb_full, n_rmu, ns = (int(v) for v in face_shape)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows = n_rmu // px
    local_cols = n_rmu // py
    g_tables = k_unfold_plan.unfold_load_tables()
    anti = bool(np.any(np.asarray(k_unfold_plan.sym_idx) >= k_unfold_plan.n_sym_spatial))
    real_t = bool(real_times) or not bool(complex_contour)
    greens = 4 if anti and not real_t else 2

    def _default_col_cuts():
        g_rsrc = getattr(g_tables, "rsrc", None)
        return None if g_rsrc is None else sorted(orbit_cuts(g_rsrc, py, ns))

    def _default_row_cuts():
        return list(orbit_cuts(g_tables.lsrc, px, ns))

    grid = build_subtile_2d_grid(
        local_rows,
        local_cols,
        target_row_slabs=int(target_row_slabs),
        target_col_slabs=int(target_col_slabs),
        row_cuts=_default_row_cuts if row_cuts is None else row_cuts,
        col_cuts=_default_col_cuts if col_cuts is None else col_cuts,
        row_plan_fn=lambda s_cols, cuts_fn: plan_windows(
            local_rows,
            _chi_row_bytes_for(
                nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=int(n_out),
                greens=greens, nu=s_cols),
            cuts_fn,
        ),
    )
    if grid is None:
        return None
    return ChiSubTile2DPlan(
        **{f.name: getattr(grid, f.name) for f in _dc_fields(SubTile2DGrid)},
        out_host_spill=bool(out_host_spill),
    )


def choose_chi_subtile_2d(
    *,
    mesh_xy: Mesh,
    kgrid: tuple[int, int, int],
    k_unfold_plan,
    face_shape: tuple[int, int, int, int],
    n_out: int,
    n_q_out: int,
    complex_contour: bool,
    real_times: bool,
    out_host_spill: bool = False,
    budget_bytes: float | None = None,
    live_room_bytes: float | None = None,
    F_bytes: float | None = None,
    _force_chi_subtile_2d: tuple[int, int] | None = None,
) -> ChiSubTile2DPlan | None:
    """Choose an automatic 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` plan for ``chi0``.

    Cascade (zero user knobs, strict ``O(1)`` HBM):
      1. If ``1×1`` resident ``"axis"`` (``conj_b=True``) + ``acc0`` + pass tile
         fits ``room``, return ``None`` (existing ``1×1`` ``"axis"``, 0 overhead).
      2. Search ``(N_mu, N_nu)`` with ``1 <= N_nu <= N_mu`` minimizing
         ``(N_mu * N_nu, N_nu, N_mu)`` such that
         ``psi_left(S_mu) + psi_right(S_nu) + acc_eff(S_mu, S_nu) + pass_tile(R(S_nu)) <= 0.90 * room``,
         where ``acc_eff = acc_sub(S_mu, S_nu)`` when ``out_host_spill=True`` and
         ``acc0`` when resident. Verify actual orbit-aligned partition against ``room``.
      3. If no ``(N_mu, N_nu)`` fits, return ``None`` (clean fallback to ``"face"``).

    Hard CPU guard: returns ``None`` on CPU unless ``_force_chi_subtile_2d`` is passed.
    """
    from distrib_la import mesh_platform
    from common.gpu_utils import device_budget_bytes
    from .greens_function_kernel import chi0_kconv_scratch
    from .subtile_stream import orbit_cuts, plan_windows

    kgrid_t = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid_t))
    nk_in, nb_full, n_rmu, ns = (int(v) for v in face_shape)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows = max(1, n_rmu // px)
    local_cols = max(1, n_rmu // py)

    if _force_chi_subtile_2d is not None:
        req_r, req_c = int(_force_chi_subtile_2d[0]), int(_force_chi_subtile_2d[1])
        return plan_chi_subtile_2d(
            mesh_xy=mesh_xy, kgrid=kgrid_t, k_unfold_plan=k_unfold_plan,
            face_shape=face_shape, n_out=n_out, complex_contour=complex_contour,
            real_times=real_times, target_row_slabs=min(local_rows, max(1, req_r)),
            target_col_slabs=min(local_cols, max(1, req_c)),
            out_host_spill=bool(out_host_spill),
        )

    platform = str(mesh_platform(mesh_xy)).upper()
    if platform == "CPU":
        return None

    ranks = max(1, int(mesh_xy.size))
    _n_faces = 1.0 if (px == py and ns != 4) else 2.0
    F_default = _n_faces * 16.0 * float(nk_in) * float(nb_full) * float(ns) * float(n_rmu) / float(ranks)
    f_b = F_default if F_bytes is None else float(F_bytes)
    b_eff: float | None
    if live_room_bytes is not None:
        room = max(0.0, float(live_room_bytes))
        b_eff = None if budget_bytes is None else float(budget_bytes)
    elif budget_bytes is not None:
        b_eff = float(budget_bytes)
        room = max(0.0, b_eff - f_b)
    else:
        from lxkit import memory as _mem
        b_eff = float(device_budget_bytes())
        live = float(_mem.room(bucketed=False)) if _mem.run() else None
        room = max(0.0, min(b_eff - f_b, live) if live is not None else (b_eff - f_b))
    headroom_target = None if b_eff is None else max(0.0, 0.84 * b_eff - f_b)

    g_tables = k_unfold_plan.unfold_load_tables()
    g_rsrc = getattr(g_tables, "rsrc", None)
    if g_rsrc is None:
        return None
    anti = bool(np.any(np.asarray(k_unfold_plan.sym_idx) >= k_unfold_plan.n_sym_spatial))
    real_t = bool(real_times) or not bool(complex_contour)
    greens = 4 if anti and not real_t else 2
    acc_full = 16.0 * float(n_out) * float(n_q_out) * float(local_rows) * float(local_cols)

    row_cuts_cache: list[int] | None = None

    def _get_row_cuts() -> list[int]:
        nonlocal row_cuts_cache
        if row_cuts_cache is None:
            row_cuts_cache = sorted(orbit_cuts(g_tables.lsrc, px, ns))
        return row_cuts_cache

    def _pass_need(s_mu: int, s_nu: int, r_val: int) -> float:
        psi_b = 16.0 * float(nk_in) * float(ns) * float(nb_full) * float(s_mu + s_nu)
        acc_b = (16.0 * float(n_out) * float(n_q_out) * float(s_mu) * float(s_nu)
                 if out_host_spill else acc_full)
        rb = _chi_row_bytes_for(
            nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=int(n_out),
            greens=greens, nu=s_nu)
        scr = float(chi0_kconv_scratch(
            kgrid=kgrid_t, n_parent=nk_in, n_rmu=px * int(r_val),
            n_right=py * int(s_nu), ns=ns, mesh=mesh_xy))
        return psi_b + acc_b + float(r_val) * float(rb) + scr

    rb_1x1 = _chi_row_bytes_for(
        nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=int(n_out),
        greens=greens, nu=local_cols)
    R_1x1, _ = plan_windows(local_rows, rb_1x1, _get_row_cuts)
    psi_1x1 = 16.0 * float(nk_in) * float(ns) * float(nb_full) * float(local_rows + local_cols)
    scr_1x1 = float(chi0_kconv_scratch(
        kgrid=kgrid_t, n_parent=nk_in, n_rmu=px * int(R_1x1),
        n_right=n_rmu, ns=ns, mesh=mesh_xy))
    need_1x1 = psi_1x1 + acc_full + float(R_1x1) * float(rb_1x1) + scr_1x1
    gate_1x1 = 0.90 * room
    if headroom_target is not None:
        gate_1x1 = min(gate_1x1, headroom_target)
    if need_1x1 <= gate_1x1:
        return None
    if room <= 0.0:
        return None

    from .subtile_stream import select_subtile_2d_grid

    row_cuts = _get_row_cuts()
    col_cuts = sorted(orbit_cuts(g_rsrc, py, ns))
    r_cache: dict[int, int] = {}

    def _need_est(est_sm: int, est_sn: int) -> float:
        r_est = r_cache.get(est_sn)
        if r_est is None:
            rb_e = _chi_row_bytes_for(
                nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=int(n_out),
                greens=greens, nu=est_sn)
            r_e, _ = plan_windows(local_rows, rb_e, lambda: row_cuts)
            r_est = r_cache[est_sn] = int(r_e)
        return _pass_need(est_sm, est_sn, r_est)

    return select_subtile_2d_grid(
        local_rows,
        local_cols,
        need_bytes_fn=_need_est,
        room_bytes=room,
        safety=0.90,
        headroom_target_bytes=headroom_target,
        max_slabs=32,
        max_row_slabs=len(row_cuts) + 1,
        max_col_slabs=len(col_cuts) + 1,
        build_fn=lambda n_mu, n_nu: plan_chi_subtile_2d(
            mesh_xy=mesh_xy, kgrid=kgrid_t, k_unfold_plan=k_unfold_plan,
            face_shape=face_shape, n_out=n_out, complex_contour=complex_contour,
            real_times=real_times, target_row_slabs=n_mu, target_col_slabs=n_nu,
            out_host_spill=bool(out_host_spill), row_cuts=row_cuts, col_cuts=col_cuts,
        ),
        verify_need_fn=lambda cand: _pass_need(cand.S_rows, cand.S_cols, cand.R),
    )


_CHI_SUBTILE_2D_KERNEL_CACHE: dict = {}
_CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE: dict = {}
_CHI_SUBTILE_RESIDENT_UPD_CACHE: dict = {}
_CHI_SUBTILE_RESIDENT_ZERO_CACHE: dict = {}
_CHI_DIRECT_RESIDENT_UPD_CACHE: dict = {}
_CHI_DIRECT_RESIDENT_ZERO_CACHE: dict = {}


def _get_chi_resident_zeros_fn(mesh_xy: Mesh, n_q_out: int, n_rmu: int):
    """Cached zero-allocator for resident ``(n_q_out, n_rmu, n_rmu)`` ``chi0`` accumulation."""
    key = (_mesh_key(mesh_xy), int(n_q_out), int(n_rmu))
    fn = _CHI_SUBTILE_RESIDENT_ZERO_CACHE.get(key)
    if fn is None:
        nq_i, nm_i = int(n_q_out), int(n_rmu)
        nat = NamedSharding(mesh_xy, P(None, "x", "y"))

        @partial(jax.jit, out_shardings=nat)
        def _mk_zeros():
            return jnp.zeros((nq_i, nm_i, nm_i), dtype=jnp.complex128)

        fn = _CHI_SUBTILE_RESIDENT_ZERO_CACHE[key] = _mk_zeros
    return fn


def _get_chi_subtile_resident_updater(mesh_xy: Mesh, S_rows: int, S_cols: int):
    """Cached rank-local donated updater copying live ``[rlo:rhi, clo:chi]`` into resident ``acc0``."""
    key = (_mesh_key(mesh_xy), int(S_rows), int(S_cols))
    fn = _CHI_SUBTILE_RESIDENT_UPD_CACHE.get(key)
    if fn is None:
        sm, sn = int(S_rows), int(S_cols)
        spec = P(None, "x", "y")

        @partial(jax.jit, donate_argnums=(0,))
        def _upd(acc0, sub, rs, rlo, rhi, cs, clo, chi):
            def _local(a, s, r0, rl, rh, c0, cl, ch):
                nq_loc = int(a.shape[0])
                cur = jax.lax.dynamic_slice(a, (jnp.int32(0), r0, c0), (nq_loc, sm, sn))
                rmask = (jnp.arange(sm, dtype=jnp.int32) >= rl) & (jnp.arange(sm, dtype=jnp.int32) < rh)
                cmask = (jnp.arange(sn, dtype=jnp.int32) >= cl) & (jnp.arange(sn, dtype=jnp.int32) < ch)
                live = rmask[:, None] & cmask[None, :]
                merged = jnp.where(live[None, :, :], s, cur)
                return jax.lax.dynamic_update_slice(a, merged, (jnp.int32(0), r0, c0))
            return jax.shard_map(
                _local, mesh=mesh_xy,
                in_specs=(spec, spec, P(), P(), P(), P(), P(), P()),
                out_specs=spec, check_vma=False,
            )(acc0, sub, rs, rlo, rhi, cs, clo, chi)

        fn = _CHI_SUBTILE_RESIDENT_UPD_CACHE[key] = _upd
    return fn


def _get_chi_minimax_kernel_subtile_2d(
    mesh_xy: Mesh, kgrid: tuple[int, int, int], nk: int, n_out: int,
    complex_contour: bool, face_shape: tuple[int, int, int, int], *,
    k_unfold_plan, plan_2d: ChiSubTile2DPlan,
    real_times: bool = False, selected_q=None, q_neg_idx=None,
):
    """Cached 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` minimax ``chi0`` kernel (1 compile across all tiles)."""
    from ffi import ffi_dial_key
    from common.fft_helpers import kconv_backend, make_flat_k_fftn
    from distrib_la import gemm_plan
    from symmetry_maps import DeviceLoadTables
    from .greens_function_kernel import build_G_tau, uses_device_conj_b
    from .subtile_stream import (GREEN_ROWS_SPEC, window_green_rows, window_load_2d)
    from .wavefunction_bundle import CHI_Q_SPEC as _chi_spec, CHI_R_SPEC as _chi_R_spec

    q_sel = _normalize_selected_q(selected_q, nk, caller="_get_chi_minimax_kernel_subtile_2d")
    q_neg_sel = _normalize_selected_q(q_neg_idx, nk, caller="_get_chi_minimax_kernel_subtile_2d")
    if q_neg_sel is not None:
        if not complex_contour:
            raise ValueError(
                "_get_chi_minimax_kernel_subtile_2d: q_neg_idx requires complex_contour=True "
                "(real-contour kernels already complete both orientations in R-space)."
            )
        expected_neg_len = nk if q_sel is None else len(q_sel)
        if len(q_neg_sel) != expected_neg_len:
            raise ValueError(
                f"_get_chi_minimax_kernel_subtile_2d: q_neg_idx length {len(q_neg_sel)} != "
                f"expected {expected_neg_len}."
            )
    kgrid_t = tuple(int(v) for v in kgrid)
    R = int(plan_2d.R)
    S_rows = int(plan_2d.S_rows)
    S_cols = int(plan_2d.S_cols)
    W_max = int(plan_2d.W_max)
    key = (
        _mesh_key(mesh_xy), kgrid_t, int(n_out), bool(complex_contour), bool(real_times),
        tuple(int(v) for v in face_shape), id(k_unfold_plan), R, S_rows, S_cols, W_max,
        q_sel, q_neg_sel, ffi_dial_key(), kconv_backend(mesh_xy, kgrid_t),
    )
    hit = _CHI_SUBTILE_2D_KERNEL_CACHE.get(key)
    if hit is not None:
        return hit

    n_q_out = nk if q_sel is None else len(q_sel)
    q_sel_np = None if q_sel is None else np.asarray(q_sel, dtype=np.int32)
    q_neg_sel_np = None if q_neg_sel is None else np.asarray(q_neg_sel, dtype=np.int32)
    nk_in, nb_full, _n_rmu, ns = (int(v) for v in face_shape)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    real_t = bool(real_times) or not bool(complex_contour)
    use_conj_right = uses_device_conj_b(mesh_xy)

    kconv, arrays = _charge_window_kconv(
        mesh_xy, kgrid_t, k_unfold_plan, R, n_out=n_out,
        complete=not complex_contour, cols=S_cols)
    chi_fftn = make_flat_k_fftn(mesh_xy, kgrid_t, _chi_spec, norm="ortho")
    chi_R_shard = NamedSharding(mesh_xy, _chi_R_spec)
    acc_shard = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    rep0, rep1, rep2 = (NamedSharding(mesh_xy, s) for s in (P(), P(None), P(None, None)))
    g_plan = gemm_plan(
        mesh_xy, m=px * R * ns, k=nb_full, n=py * S_cols * ns, nq=nk_in,
        dtype=jnp.complex128, layout="axis", enable_active_range=True, warmup=False)
    nodes_shard = MinimaxNodes(t=rep1, alpha=rep1 if n_out == 1 else rep0)

    def _integrate_subtile(nodes, psi_left_b, psi_right_c, mask_v, mask_c,
                           enk_full, vmax, cmin, row_windows, col_spec, placed):
        sub_acc = jax.lax.with_sharding_constraint(
            jnp.zeros((n_out, n_q_out, px * S_rows, py * S_cols), dtype=jnp.complex128),
            acc_shard)
        alpha_rows = nodes.alpha[:, None] if n_out == 1 else jnp.transpose(nodes.alpha)
        load = DeviceLoadTables(*placed)
        q_sel_arr = None if q_sel_np is None else jnp.asarray(q_sel_np, dtype=jnp.int32)
        q_neg_sel_arr = None if q_neg_sel_np is None else jnp.asarray(q_neg_sel_np, dtype=jnp.int32)
        cs, clo, chi = col_spec[0], col_spec[1], col_spec[2]

        def _finish_out(acc_o):
            value_o = chi_fftn(acc_o)
            if q_sel_arr is not None:
                if q_neg_sel_arr is not None:
                    return (jnp.take(value_o, q_sel_arr, axis=0)
                            + jnp.conj(jnp.take(value_o, q_neg_sel_arr, axis=0)))
                return jnp.take(value_o, q_sel_arr, axis=0)
            if q_neg_sel_arr is not None:
                return value_o + jnp.conj(jnp.take(value_o, q_neg_sel_arr, axis=0))
            return value_o

        def _pass_step(cur_sub, row_spec):
            s_full, s_rel, lo, hi = jax.lax.optimization_barrier(
                (row_spec[0], row_spec[1], row_spec[2], row_spec[3]))

            def _do_pass(a_sub):
                left = window_green_rows(psi_left_b, mesh_xy, s_rel, R)
                pass_load = window_load_2d(
                    load, mesh_xy, s_full, lo, hi, R, cs, clo, chi, S_cols, ns)
                live_r = jnp.stack([lo, hi]).astype(jnp.int32)
                zero = jax.lax.with_sharding_constraint(
                    jnp.zeros((n_out, nk, px * R, py * S_cols), jnp.complex128), acc_shard)

                def _node(acc_n, xs):
                    t_scalar, alpha_col = jax.lax.optimization_barrier(xs)
                    tau = jnp.real(t_scalar).astype(jnp.float64) if real_t else t_scalar
                    t_c = tau if real_t else jnp.conj(tau)
                    green = lambda t, ref, mask: build_G_tau(
                        left, None, enk_full, t, e_ref=ref, mask=mask, layout="axis",
                        gemm=g_plan, k_unfold_plan=k_unfold_plan, trim_zero_bands=True,
                        unfold=False, real_weights=real_t, right=psi_right_c,
                        conj_right=use_conj_right)
                    Gv = green(-tau, vmax, mask_v)
                    Gc = green(t_c, cmin, mask_c)
                    partners = () if Gv.conj_partner else (Gv.transpose, Gc.transpose)
                    return kconv(acc_n, Gv.G, Gc.G, alpha_col.astype(jnp.complex128),
                                 *partners, load=pass_load, live=live_r), None

                acc_n, _ = jax.lax.scan(_node, zero, (nodes.t, alpha_rows), unroll=1)
                value = jnp.stack([_finish_out(acc_n[o]) for o in range(n_out)])

                def _write_rows(a_loc, v_loc, sr, lo_, hi_):
                    cur = jax.lax.dynamic_slice_in_dim(a_loc, sr, R, axis=2)
                    keep = (jnp.arange(R, dtype=jnp.int32) >= lo_) & (jnp.arange(R, dtype=jnp.int32) < hi_)
                    upd = jnp.where(keep[None, None, :, None], v_loc, cur)
                    return jax.lax.dynamic_update_slice_in_dim(a_loc, upd, sr, axis=2)

                return jax.shard_map(
                    _write_rows, mesh=mesh_xy,
                    in_specs=(P(None, None, "x", "y"), P(None, None, "x", "y"), P(), P(), P()),
                    out_specs=P(None, None, "x", "y"), check_vma=False,
                )(a_sub, value, s_rel, lo, hi)

            return jax.lax.cond(hi > lo, _do_pass, lambda a: a, cur_sub), None

        sub_acc, _ = jax.lax.scan(_pass_step, sub_acc, row_windows, unroll=1)
        return tuple(sub_acc[o] for o in range(n_out))

    in_shardings = (
        nodes_shard, NamedSharding(mesh_xy, GREEN_ROWS_SPEC),
        NamedSharding(mesh_xy, P(None, None, "y")), rep2, rep2, rep2, rep0, rep0,
        rep2, rep1, tuple(a.sharding for a in arrays),
    )
    if n_out >= 2:
        program = jax.jit(_integrate_subtile, in_shardings=in_shardings,
                          out_shardings=tuple(chi_R_shard for _ in range(n_out)))
    else:
        @partial(jax.jit, in_shardings=in_shardings, out_shardings=chi_R_shard)
        def program(*args):
            return _integrate_subtile(*args)[0]
    kernel = _BoundTail(program, (arrays,))
    _CHI_SUBTILE_2D_KERNEL_CACHE[key] = kernel
    return kernel


def _get_chi_direct_resident_zeros_fn(mesh_xy: Mesh, n_out: int, n_q_out: int, n_rmu: int):
    """Cached zero-allocator for resident 4D ``(n_out, n_q_out, n_rmu, n_rmu)`` direct χ₀."""
    key = (_mesh_key(mesh_xy), int(n_out), int(n_q_out), int(n_rmu))
    fn = _CHI_DIRECT_RESIDENT_ZERO_CACHE.get(key)
    if fn is None:
        no_i, nq_i, nm_i = int(n_out), int(n_q_out), int(n_rmu)
        nat = NamedSharding(mesh_xy, P(None, None, "x", "y"))

        @partial(jax.jit, out_shardings=nat)
        def _mk_zeros():
            return jnp.zeros((no_i, nq_i, nm_i, nm_i), dtype=jnp.complex128)

        fn = _CHI_DIRECT_RESIDENT_ZERO_CACHE[key] = _mk_zeros
    return fn


def _get_chi_direct_subtile_resident_updater(mesh_xy: Mesh, S_rows: int, S_cols: int):
    """Cached rank-local donated updater copying live 4D ``[rlo:rhi, clo:chi]`` into resident carry."""
    key = (_mesh_key(mesh_xy), int(S_rows), int(S_cols))
    fn = _CHI_DIRECT_RESIDENT_UPD_CACHE.get(key)
    if fn is None:
        sm, sn = int(S_rows), int(S_cols)
        spec = P(None, None, "x", "y")

        @partial(jax.jit, donate_argnums=(0,))
        def _upd(acc0, sub, rs, rlo, rhi, cs, clo, chi):
            def _local(a, s, r0, rl, rh, c0, cl, ch):
                no_loc, nq_loc = int(a.shape[0]), int(a.shape[1])
                cur = jax.lax.dynamic_slice(
                    a, (jnp.int32(0), jnp.int32(0), r0, c0), (no_loc, nq_loc, sm, sn),
                )
                rmask = (jnp.arange(sm, dtype=jnp.int32) >= rl) & (jnp.arange(sm, dtype=jnp.int32) < rh)
                cmask = (jnp.arange(sn, dtype=jnp.int32) >= cl) & (jnp.arange(sn, dtype=jnp.int32) < ch)
                live = rmask[:, None] & cmask[None, :]
                merged = jnp.where(live[None, None, :, :], s, cur)
                return jax.lax.dynamic_update_slice(a, merged, (jnp.int32(0), jnp.int32(0), r0, c0))

            return jax.shard_map(
                _local, mesh=mesh_xy,
                in_specs=(spec, spec, P(), P(), P(), P(), P(), P()),
                out_specs=spec, check_vma=False,
            )(acc0, sub, rs, rlo, rhi, cs, clo, chi)

        fn = _CHI_DIRECT_RESIDENT_UPD_CACHE[key] = _upd
    return fn


def _get_chi_direct_kernel_subtile_2d(
    mesh_xy: Mesh,
    kgrid: tuple[int, int, int],
    n_out: int,
    face_shape: tuple[int, int, int, int],
    *,
    k_unfold_plan,
    plan_2d,
    selected_q,
    ordered: bool = False,
    band_ranges=None,
    node_poly: bool = True,
):
    """Cached 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` tangential direct χ₀ kernel (1 compile/grid)."""
    import minimax
    from ffi import ffi_dial_key
    from common.fft_helpers import kconv_backend, make_flat_k_fftn
    from distrib_la import gemm_plan
    from runtime.tiles import tile_units
    from symmetry_maps import DeviceLoadTables
    from .contour_accumulator import contour_block_accumulate_local
    from .greens_function_kernel import build_G_tau, uses_device_conj_b
    from .subtile_stream import GREEN_ROWS_SPEC, window_green_rows, window_load_2d
    from .wavefunction_bundle import CHI_Q_SPEC as _chi_spec

    kgrid_t = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid_t))
    q_sel = _normalize_selected_q(selected_q, nk, caller="_get_chi_direct_kernel_subtile_2d")
    if q_sel is None:
        raise ValueError("_get_chi_direct_kernel_subtile_2d requires selected_q")
    R = int(plan_2d.R)
    S_rows = int(plan_2d.S_rows)
    S_cols = int(plan_2d.S_cols)
    W_max = int(plan_2d.W_max)
    br_key = None if band_ranges is None else tuple((int(a), int(b)) for a, b in band_ranges)
    plan_ref = weakref.ref(k_unfold_plan)
    key = (
        _mesh_key(mesh_xy), kgrid_t, int(n_out), bool(ordered), bool(node_poly),
        tuple(int(v) for v in face_shape), plan_ref, R, S_rows, S_cols, W_max,
        q_sel, br_key, ffi_dial_key(), kconv_backend(mesh_xy, kgrid_t),
    )
    hit = _CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE.get(key)
    if hit is not None:
        return hit

    def _negate(rows):
        coords = np.unravel_index(np.asarray(rows), kgrid_t)
        return tuple(
            int(i) for i in np.ravel_multi_index(
                tuple((-c) % dim for c, dim in zip(coords, kgrid_t)), kgrid_t,
            )
        )

    physical = bool(ordered)
    gather_q = _negate(q_sel) if physical else q_sel
    reverse_q = _negate(gather_q)
    n_q_out = len(q_sel)
    gather_q_np = np.asarray(gather_q, dtype=np.int32)
    reverse_q_np = np.asarray(reverse_q, dtype=np.int32)
    both_q_np = np.concatenate([gather_q_np, reverse_q_np])

    nk_in, nb_full, _n_rmu, ns = (int(v) for v in face_shape)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    use_conj_right = uses_device_conj_b(mesh_xy)

    kconv, arrays = _charge_window_kconv(
        mesh_xy, kgrid_t, k_unfold_plan, R, n_out=1, complete=False, cols=S_cols,
    )
    chi_fftn = make_flat_k_fftn(mesh_xy, kgrid_t, _chi_spec, norm="ortho")
    selected_shard = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    rep0, rep1, rep2 = (NamedSharding(mesh_xy, s) for s in (P(), P(None), P(None, None)))
    g_plan = gemm_plan(
        mesh_xy, m=px * R * ns, k=nb_full, n=py * S_cols * ns, nq=nk_in,
        dtype=jnp.complex128, layout="axis", enable_active_range=(br_key is not None), warmup=False,
    )
    pass_active = (
        tuple(g_plan.prepare_active_range(*bounds) for bounds in br_key)
        if br_key is not None else (None, None)
    )
    n_cap = int(minimax.RESPONSE_NODE_CAPACITY)
    chunk_bytes = 2 * 16 * n_q_out * R * S_cols
    chunk = max(1, int(tile_units(chunk_bytes, n_cap)))
    spec_c = P(None, None, "x", "y")

    def _integrate_direct_subtile(
        time_nodes,
        projection_rows,
        psi_left_b,
        psi_right_c,
        enk_full,
        occ_f,
        occ_u,
        energy_reference,
        *tail_args,
    ):
        if node_poly:
            poly, row_windows, col_spec, placed = tail_args
        else:
            poly = None
            row_windows, col_spec, placed = tail_args

        sub_acc = jax.lax.with_sharding_constraint(
            jnp.zeros((int(n_out), n_q_out, px * S_rows, py * S_cols), dtype=jnp.complex128),
            selected_shard,
        )
        load = DeviceLoadTables(*placed)
        cs, clo, chi_c = col_spec[0], col_spec[1], col_spec[2]

        live = (jnp.any(projection_rows[0] != 0, axis=0)
                | jnp.any(projection_rows[1] != 0, axis=0))
        count = jnp.max(jnp.where(live, jnp.arange(live.shape[0]) + 1, 0)).astype(jnp.int32)
        n_cap_w = int(projection_rows.shape[-1])
        n_chunks_cap = -(-n_cap_w // chunk)
        weights = jnp.pad(projection_rows, ((0, 0), (0, 0), (0, n_chunks_cap * chunk - n_cap_w)))
        n_chunks = ((count + chunk - 1) // chunk).astype(jnp.int32)
        live_outputs = jnp.max(
            jnp.where(
                jnp.any(weights != 0, axis=(0, 2)),
                jnp.arange(1, int(n_out) + 1, dtype=jnp.int32),
                0,
            )
        ).astype(jnp.int32)

        def _oriented(weight, t):
            return (jnp.conj(weight), jnp.conj(t)) if physical else (weight, t)

        def _node_band_weights(index):
            if poly is not None:
                pf = jax.lax.dynamic_index_in_dim(poly[0], index, axis=1, keepdims=False)
                pu = jax.lax.dynamic_index_in_dim(poly[1], index, axis=1, keepdims=False)
                el = enk_full - energy_reference[0]
                eu = enk_full - energy_reference[1]
                return (
                    occ_f * (pf[0] + el * (pf[1] + el * (pf[2] + el * pf[3]))),
                    occ_u * (pu[0] + eu * (pu[1] + eu * (pu[2] + eu * pu[3]))),
                )
            return tuple(
                w if w.ndim == 2 else jax.lax.dynamic_index_in_dim(w, index, axis=0, keepdims=False)
                for w in (occ_f, occ_u)
            )

        def _pass_step(cur_sub, row_spec):
            s_full, s_rel, lo, hi = jax.lax.optimization_barrier(
                (row_spec[0], row_spec[1], row_spec[2], row_spec[3]),
            )

            def _do_pass(a_sub):
                left = window_green_rows(psi_left_b, mesh_xy, s_rel, R)
                pass_load = window_load_2d(
                    load, mesh_xy, s_full, lo, hi, R, cs, clo, chi_c, S_cols, ns,
                )
                live_r = jnp.stack([lo, hi]).astype(jnp.int32)
                ones = jnp.ones((1,), jnp.complex128)

                def _node_rows(index):
                    time, lower_w, upper_w = jax.lax.optimization_barrier(
                        (time_nodes[index], *_node_band_weights(index)),
                    )

                    def _parent(weight, t, ref, current):
                        weight, t = _oriented(weight, t)
                        return build_G_tau(
                            left, None, enk_full, t, e_ref=ref,
                            band_weight=weight, layout="axis", gemm=g_plan,
                            k_unfold_plan=k_unfold_plan, unfold=False,
                            prepared_active_gemm=pass_active[int(current)],
                            real_weights=False, right=psi_right_c,
                            conj_right=use_conj_right,
                        )

                    lower = _parent(lower_w, -time, energy_reference[0], False)
                    upper = _parent(upper_w, jnp.conj(time), energy_reference[1], True)
                    partners = (
                        () if lower.conj_partner and upper.conj_partner
                        else (lower.partner(), upper.partner())
                    )
                    if getattr(kconv, "q_store", False):
                        sel = kconv(
                            None, lower.G, upper.G, ones, *partners,
                            rows=both_q_np, load=pass_load, live=live_r,
                        )[0]
                        ahead, behind = sel[:n_q_out], sel[n_q_out:]
                    else:
                        zero = jax.lax.with_sharding_constraint(
                            jnp.zeros((1, nk, px * R, py * S_cols), jnp.complex128),
                            selected_shard,
                        )
                        value = chi_fftn(
                            kconv(zero, lower.G, upper.G, ones, *partners,
                                  load=pass_load, live=live_r)[0]
                        )
                        ahead = jnp.take(value, jnp.asarray(gather_q_np, jnp.int32), axis=0)
                        behind = jnp.take(value, jnp.asarray(reverse_q_np, jnp.int32), axis=0)
                    ahead, behind = (
                        (jnp.conj(ahead), behind) if physical else (ahead, jnp.conj(behind))
                    )
                    return jax.lax.with_sharding_constraint(
                        jnp.stack([ahead, behind]), selected_shard,
                    )

                def _skipped():
                    return jax.lax.with_sharding_constraint(
                        jnp.zeros((2, n_q_out, px * R, py * S_cols), jnp.complex128),
                        selected_shard,
                    )

                def _block_add(acc_in, plane, projection, live_terms):
                    def _local(a, r, w, t, o, sr):
                        valid = jnp.asarray([R, a.shape[3]], jnp.int32)
                        return contour_block_accumulate_local(
                            a, r, w, valid, m0=sr, n0=0, sets=2, terms=t, outputs=o,
                        )

                    return jax.shard_map(
                        _local, mesh=mesh_xy,
                        in_specs=(spec_c, spec_c, P(), P(), P(), P()),
                        out_specs=spec_c, check_vma=False,
                    )(acc_in, plane, projection, live_terms, live_outputs, s_rel)

                def _chunk_body(state):
                    c, acc = state

                    def _one(_, j):
                        n_idx = c * chunk + j
                        return None, jax.lax.cond(n_idx < count, lambda: _node_rows(n_idx), _skipped)

                    _, rows = jax.lax.scan(_one, None, jnp.arange(chunk, dtype=jnp.int32), unroll=1)
                    w = jax.lax.optimization_barrier(
                        jax.lax.dynamic_slice_in_dim(weights, c * chunk, chunk, axis=2),
                    )
                    projection = jnp.transpose(w, (2, 0, 1)).reshape(2 * chunk, -1)
                    live_terms = (2 * jnp.clip(count - c * chunk, 0, chunk)).astype(jnp.int32)
                    plane = rows.reshape((2 * chunk, n_q_out, px * R, py * S_cols))
                    acc = _block_add(acc, plane, projection, live_terms)
                    return c + 1, acc

                _, out_sub = jax.lax.while_loop(
                    lambda st: st[0] < n_chunks, _chunk_body, (jnp.zeros((), jnp.int32), a_sub),
                )
                return out_sub

            return jax.lax.cond(hi > lo, _do_pass, lambda a: a, cur_sub), None

        sub_acc, _ = jax.lax.scan(_pass_step, sub_acc, row_windows, unroll=1)
        return sub_acc

    in_shardings = (
        rep1, rep0,
        NamedSharding(mesh_xy, GREEN_ROWS_SPEC),
        NamedSharding(mesh_xy, P(None, None, "y")),
        rep2, rep2, rep2, rep0,
    ) + ((rep0,) if node_poly else ()) + (
        rep2, rep1, tuple(a.sharding for a in arrays),
    )
    program = jax.jit(
        _integrate_direct_subtile,
        in_shardings=in_shardings,
        out_shardings=selected_shard,
    )
    kernel = _BoundTail(program, (arrays,))
    _CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE[key] = kernel
    weakref.finalize(k_unfold_plan, _CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE.pop, key, None)
    return kernel


def _chi_face_panel_count(*, nk_in: int, nb_full: int, n_rmu: int, ns: int, R: int, mesh_xy: Mesh) -> int:
    """Compute exact SUMMA panel count for a ``face``-layout ``chi0`` Green build."""
    from .greens_function_kernel import green_panel_bytes
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nu = max(1, int(n_rmu) // py)
    tile_b = green_panel_bytes(
        n_rows=int(nk_in), m=px * int(R) * int(ns), n=int(n_rmu) * int(ns), mesh=mesh_xy)
    per_col = max(1, 16 * int(nk_in) * (int(R) * int(ns) + nu * int(ns)))
    max_panel_k = max(1, int(nb_full) // max(1, px))
    panel_k = max(1, min(max_panel_k, int(tile_b) // per_col))
    return max(1, int(math.ceil(int(nb_full) / panel_k)))


def _get_chi_fractional_contour_kernel(
    mesh_xy: Mesh, kgrid: tuple[int, int, int], n_out: int,
    *, layout: str = "face", face_shape=None, k_unfold_plan=None,
    ordered=False, left_is_nmu: bool = False,
):
    """Build the face or parent retarded response on one positive-time sweep.

    ``ordered=True`` returns the physical orientation ``FT_q[chi]`` on every
    full-grid row (:func:`_get_chi_fractional_contour_kernel_face`).
    """
    from ffi import ffi_dial_key

    grid = tuple(int(n) for n in kgrid)
    n_out = int(n_out)
    if n_out < 1:
        raise ValueError("fractional contour chi0 requires at least one output")
    if layout not in ("face", "axis"):
        raise ValueError(
            f"_get_chi_fractional_contour_kernel: layout must be 'face' "
            f"got {layout!r}")
    ordered = bool(ordered)
    left_is_nmu = bool(left_is_nmu)
    cache_key = ("fractional_contour", _mesh_key(mesh_xy), grid, ffi_dial_key(),
                 n_out, layout, face_shape, id(k_unfold_plan), ordered, left_is_nmu)
    if cache_key in _chi_minimax_kernel_cache:
        return _chi_minimax_kernel_cache[cache_key]

    if face_shape is None:
        raise ValueError(
            "_get_chi_fractional_contour_kernel(layout='face') requires "
            "face_shape=(nk, nb_full, n_rmu, nspinor)")
    kernel = _get_chi_fractional_contour_kernel_face(
        mesh_xy, grid, n_out, face_shape, k_unfold_plan=k_unfold_plan,
        layout=layout, ordered=ordered, left_is_nmu=left_is_nmu)
    _chi_minimax_kernel_cache[cache_key] = kernel
    return kernel


def _get_chi_fractional_contour_kernel_face(
    mesh_xy: Mesh, kgrid: tuple[int, int, int], n_out: int, face_shape,
    *, k_unfold_plan=None, layout="face", selected_q=None, pair_mode="retarded",
    bank_carry=False, ordered=False, vertex=False, band_ranges=None, stream_pass=None,
    sum_layout="axis", node_poly=False, left_is_nmu=False,
):
    """Integrate the retarded response using final occupied and unoccupied band weights.

    ``selected_q`` selects canonical full-grid q rows before accumulation and
    returns ``[parent, output, mu_x, mu_y]`` at ``P(None,None,'x','y')``;
    ``pair_mode="laplace"`` accumulates the remote Laplace-cell correlation.
    ``pair_mode="direct"`` takes shared complex times ``t[n]`` and weights
    ``projection_rows[2, n_out, n]``: each node is ONE Green pair A(t); row 0
    weights A(t) at q, row 1 weights conj(A(t)) at -q, which is the reverse
    orientation at time conj(t).  Its band weights ``occ_f``/``occ_u`` are
    shared ``[nk, nb]`` or one ``[n, nk, nb]`` row per node (the exact moments,
    ``gw.response_bank.compute_moment_bank``: t = 0 and powers of the energy).

    Orientation. With ``FT_q[f](mu,nu) = sum_R f(r_mu, r_nu+R) e^{iq.R}`` (the
    transform under which Sigma's ``G_{k-q} W_q`` contraction is exact), the
    incumbent trace returns ``FT_q[chi^T]``: ``conj(build_G_tau(w, t))`` is
    ``build_G_tau(conj w, conj t)^T`` and the forward q FFT labels ``-q``.
    ``ordered=True`` (time reversal measured broken) and ``laplace_ordered``
    return the physical ``FT_q[chi]``: G is built as ``build_G_tau(conj w,
    conj t)`` and the rows are gathered at ``-q``, exactly the incumbent row
    ``-q`` transposed. Without ``selected_q`` the finished full-grid rows are
    permuted by the q negation instead of gathered. Time-reversal-symmetric
    banks keep the incumbent trace, where the two orientations are equal.

    ``vertex`` (a :class:`gw.photon_layout.PhotonFamilies`) is the
    four-current stream: each psi argument is the ``(charge, current)``
    family pair of raw-parent faces.  Each Dirac-half quadrant of a family
    pair's Green is built on the parents only and mathdx mode 11 unfolds it
    on the load with the two families' plans; the Dirac vertices act on its
    spin indices in the kconv call's Mid,
    ``chi^AB = sum_ab (J_A G^> J_B^dagger)_ab conj(G^<)_ab``
    (:func:`_photon_chi_kconvs`).  One quadrant's two Greens are live at a
    time.  Each channel plane is transformed within the node and only its
    selected q and -q rows are kept, in the families' packed photon layout;
    those rows cross into the canonical layout once per call.  The stream
    requires ``selected_q``.  No psi face and no Green is unfolded.  The
    direct stream runs on the sub-tile engine (``gw.subtile_stream``): per
    family pair, row passes of the left family's orbit-closed rows, each
    node's quadrant Greens from the band-complete ψ rows by one local GEMM
    each (``band_ranges``: the active bands), its kconv calls on the pass only.

    ``stream_pass`` (direct bank carry on the row-pass engine only) runs one
    segment of that engine (:func:`stream_segments`): the donated carry is
    that segment's ``[n_out, q, px*rows, py*cols]`` sub-tile and nothing
    crosses layouts (the streamed bank, ``file_io.slab_io.StreamedBank``).
    """
    from common.fft_helpers import make_flat_k_fftn
    from distrib_la import gemm_plan
    from .greens_function_kernel import build_G_tau
    from .wavefunction_bundle import (
        G_FFT7D_SPEC,
        G_FLATK_SPEC,
        CHI_Q_SPEC,
        CHI_R_SPEC,
        PSI_MUN_SPEC,
        PSI_NMU_SPEC,
    )

    from common.wfn_layout import psi_specs
    if sum_layout not in ("axis", "face"):
        raise ValueError(f"Response sum-band layout must be axis or face, got {sum_layout!r}")
    PSI_NMU_SPEC, PSI_MUN_SPEC = psi_specs(layout)
    if pair_mode not in ("retarded", "laplace", "laplace_ordered", "kms_static", "windowed", "direct"):
        raise ValueError(f"unknown response pair mode: {pair_mode}")
    if bank_carry and selected_q is None:
        raise ValueError("bank carry requires selected q rows")
    if pair_mode != "retarded" and selected_q is None:
        raise ValueError("Laplace bank correlations require selected_q")
    if selected_q is not None:
        from .contour_accumulator import contour_accumulator
        accumulate_selected = contour_accumulator(mesh_xy)
    grid = tuple(int(n) for n in kgrid)
    nk = int(np.prod(grid))
    n_out = int(n_out)
    if selected_q is not None:
        selected_q = tuple(int(q) for q in selected_q)
        if (not selected_q or len(set(selected_q)) != len(selected_q)
                or min(selected_q) < 0 or max(selected_q) >= nk):
            raise ValueError(
                "GATE response_selected_q: got invalid selected_q; want unique "
                "full-grid indices; why: bank parent rows must be explicit")
    physical = bool(ordered) or pair_mode == "laplace_ordered"
    photon = vertex if vertex else None
    if photon is not None and (not physical or k_unfold_plan is not None
                               or layout != "face" or selected_q is None):
        raise ValueError(
            "GATE response_vertex: got a four-current stream with "
            f"ordered={physical}, k_unfold_plan={k_unfold_plan is not None}, "
            f"layout={layout!r}, selected_q={selected_q is not None}; want the ordered face stream "
            "on selected parent rows with the families' own plans; why: the "
            "current vertices act on the physical orientation's Green, the "
            "family plans are the only k transport, and a node keeps only its "
            "parent rows")
    def negate(rows):
        coords = np.unravel_index(np.asarray(rows), grid)
        return tuple(int(i) for i in np.ravel_multi_index(
            tuple((-c) % n for c, n in zip(coords, grid)), grid))

    gather_q = selected_q
    negate_full_q = None
    if physical:
        negated = negate(np.arange(nk) if selected_q is None else selected_q)
        if selected_q is None:
            negate_full_q = negated
        else:
            gather_q = negated
    # A direct node's reverse orientation is conj(A(t)); its q rows are the
    # conjugated -q rows of the same transform (FFT[conj a](q) = conj FFT[a](-q)).
    reverse_q = None if gather_q is None else negate(gather_q)
    selected_shard = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    plane_shard = NamedSharding(mesh_xy, P(None, None, None, "x", "y"))
    nk_shape, nb_full, n_rmu, ns = (int(v) for v in face_shape)
    # Raw-parent transport (``k_unfold_plan``): the two G's are contracted
    # on the n_parent packed parent faces and unfolded to full k in PACKED
    # centroid order before the FFT -- the minimax kernel's own seam
    # (``_get_chi_minimax_kernel_face``) -- and the finished χ0(q) is
    # restored to the canonical order at the end.
    expected_input_nk = (
        nk if k_unfold_plan is None else int(k_unfold_plan.n_parent))
    if photon is not None:
        expected_input_nk = photon.n_parent
    if nk_shape != expected_input_nk:
        raise ValueError(
            f"_get_chi_fractional_contour_kernel_face: face_shape "
            f"nk={nk_shape} does not match the expected input k extent "
            f"{expected_input_nk}")
    if k_unfold_plan is not None and int(k_unfold_plan.n_full) != nk:
        raise ValueError(
            "_get_chi_fractional_contour_kernel_face: plan n_full "
            f"{k_unfold_plan.n_full} != prod(kgrid)={nk}.")

    kconv_serves = (selected_q is not None and photon is None and k_unfold_plan is not None
                    and pair_mode in ("direct", "retarded", "kms_static"))
    direct_subtile = kconv_serves and pair_mode == "direct"
    G_fftn = None if (photon is not None or direct_subtile) else make_flat_k_fftn(
        mesh_xy, grid, G_FFT7D_SPEC, norm="ortho")
    chi_fftn = make_flat_k_fftn(
        mesh_xy, grid, CHI_Q_SPEC, norm="ortho")
    G_shard = NamedSharding(mesh_xy, G_FLATK_SPEC)
    chi_R_shard = NamedSharding(mesh_xy, CHI_R_SPEC)
    rep2 = NamedSharding(mesh_xy, P(None, None))
    rep1 = NamedSharding(mesh_xy, P(None))
    rep0 = NamedSharding(mesh_xy, P())
    left_is_nmu = bool(left_is_nmu)
    if left_is_nmu and photon is not None:
        raise ValueError(
            "_get_chi_fractional_contour_kernel_face: left_is_nmu=True is unsupported for bispinor photon streams"
        )
    psi_nmu_shard = NamedSharding(mesh_xy, PSI_NMU_SPEC)
    psi_mun_shard = psi_nmu_shard if left_is_nmu else NamedSharding(mesh_xy, PSI_MUN_SPEC)
    mun_input = (psi_mun_shard, psi_mun_shard) if photon else psi_mun_shard
    nmu_input = (psi_nmu_shard, psi_nmu_shard) if photon else psi_nmu_shard

    # One fixed contraction route is shared by every Gf and Gu build.
    # Face photon families exchange bounded band panels (one route for every
    # family pair's shape); axis carriers already replicate bands and use the
    # service's local contraction.  Every GEMM plan here is traced into
    # ``integrate`` only, so none is warmed: a warmed face plan ran two
    # cuBLASMp GEMMs on dummy operands at each program build (2.2 s of NCCL
    # broadcasts per row-pass program at Ni 20³ P64), and the face Green
    # route never calls that kernel (``face_green_product``).
    if band_ranges is not None and pair_mode != "direct":
        raise ValueError("prepared response band ranges require the direct stream")
    if node_poly and pair_mode != "direct":
        raise ValueError("node polynomial band weights require the direct stream")
    if photon is not None:
        g_plan = None
        if pair_mode == "windowed":
            raise ValueError(
                "GATE response_vertex: got pair_mode='windowed' for the four-current "
                "stream; want direct, retarded, kms_static or laplace_ordered; why: the "
                "four-current correlations run on the sub-tile engine, which has no "
                "window branch")
        if n_rmu != photon.layout.packed_extent or ns != 4:
            raise ValueError(
                f"four-current stream: face_shape extent {n_rmu}, spin {ns}; want "
                f"the canonical photon extent {photon.layout.packed_extent} and "
                "four spinor components")
        # The four-current stream transports Dirac-half quadrants (plan.dirac_halves).
        halves = tuple(plan.dirac_halves() for plan in photon.plans)
        if not np.array_equal(halves[0][1], halves[1][1]):
            raise ValueError("four-current stream: the family plans disagree on spatial parity")
        half_plans, half_parity = tuple(h[0] for h in halves), halves[0][1]
    elif direct_subtile:
        g_plan = None
    else:
        g_plan = gemm_plan(mesh_xy, m=n_rmu * ns, k=nb_full, n=n_rmu * ns,
                           nq=nk_shape, dtype=jnp.complex128, layout=layout,
                           enable_active_range=band_ranges is not None and layout == "axis",
                           warmup=False)
    # Four-current stream on raw-parent plans: each quadrant's parent Green pair
    # goes straight into mathdx mode 11 with the channel vertices (unfold on the
    # load, the traces in its Mid); no full-k Green exists.  A grid mathdx cannot
    # hold takes the kconv call's XLA arm (ffi.fft.mathdx_refusal).
    from symmetry_maps import DeviceLoadTables
    photon_kconvs = None
    if photon is not None:
        # Every four-current mode runs on the sub-tile engine: per family pair,
        # row passes, node chunk and channel blocks from runtime.tiles and the
        # shapes; each pass's quadrant Greens are local GEMMs on the pass's
        # band-complete ψ rows.  A Laplace node keeps both occupation
        # orientations' rows (four row sets), every other mode two.
        import minimax
        from .photon_layout import FAMILY_PAIRS, family_channels
        px = int(mesh_xy.shape["x"])
        photon_sets = 4 if pair_mode == "laplace_ordered" else 2
        # The direct rule pads its nodes to the capacity; the other modes'
        # rules are a few nodes, accumulated one at a time.
        photon_plans = _photon_pass_plans(
            mesh_xy, grid, photon, half_plans, n_band=nb_full, q_count=len(selected_q),
            n_nodes=minimax.RESPONSE_NODE_CAPACITY if pair_mode == "direct" else 1,
            n_sets=photon_sets)
        # Each family pair's passes are windows of plan.rows rows: one kconv call per
        # quadrant and one GEMM plan serve them all.  A segment program
        # (``stream_pass``, the family pair) serves every pass of its pair.
        if stream_pass is not None and not 0 <= int(stream_pass) < len(photon_plans):
            raise ValueError(f"GATE response_stream_pass: family pair {stream_pass} of "
                             f"{len(photon_plans)} four-current streams")
        photon_gemms = tuple(
            gemm_plan(mesh_xy, m=px * plan.rows * 2, k=nb_full,
                      n=photon.packed_layout.carrier_extent(family_channels(R)[0]) * 2,
                      nq=nk_shape, dtype=jnp.complex128, layout=sum_layout,
                      enable_active_range=band_ranges is not None, warmup=False)
            if stream_pass is None or int(stream_pass) == i_pair else None
            for i_pair, ((_, R), plan) in enumerate(zip(FAMILY_PAIRS, photon_plans)))
        photon_active = tuple(
            (tuple(g.prepare_active_range(*bounds) for bounds in band_ranges)
             if band_ranges is not None and g is not None and sum_layout == "axis" else (None, None))
            for g in photon_gemms)
        if jax.process_index() == 0 and stream_pass is None:
            log.debug(f"Response four-current {pair_mode} stream: row passes (CC, CT, TC, TT) "
                  f"{tuple(len(plan.passes) for plan in photon_plans)} of "
                  f"{tuple(plan.rows for plan in photon_plans)} "
                  f"local rows, {tuple(plan.chunk for plan in photon_plans)} node(s) "
                  "per accumulate")
        photon_kconvs, (kconv_index, kconv_arrays, kconv_specs) = _photon_stream_kconvs(
            mesh_xy, grid, half_plans, half_parity, tuple(plan.rows for plan in photon_plans))
    active_gemms = (tuple(g_plan.prepare_active_range(*bounds) for bounds in band_ranges)
                    if band_ranges is not None and g_plan is not None and layout == "axis"
                    else (None, None))
    # Selected charge streams on a raw-parent plan form each node's correlation
    # with mathdx mode 11 from the two parent Greens (``correlation_rows``): no
    # full-k Green, no transform of either Green, no XLA spin trace.  The direct
    # stream runs its rule sub-tile by sub-tile (``gw.subtile_stream``): row
    # passes of orbit-closed rows, each node's parent Greens from the
    # band-complete ψ rows by one local GEMM, its kconv call on the pass only.
    chi_kconv = chi_tables = subtile = None
    if direct_subtile:
        import minimax
        px = int(mesh_xy.shape["x"])
        subtile = _direct_pass_plan(mesh_xy, grid, k_unfold_plan, n_rmu=n_rmu, ns=ns,
                                    n_band=nb_full, q_count=len(selected_q),
                                    n_nodes=minimax.RESPONSE_NODE_CAPACITY)
        # Every pass is one window of subtile.rows rows: one kconv call, one GEMM plan.
        pass_kconv, pass_arrays = _charge_window_kconv(mesh_xy, grid, k_unfold_plan, subtile.rows)
        pass_gemm = gemm_plan(mesh_xy, m=px * subtile.rows * ns, k=nb_full, n=n_rmu * ns,
                              nq=nk_shape, dtype=jnp.complex128, layout=sum_layout,
                              enable_active_range=band_ranges is not None, warmup=False)
        pass_active = (tuple(pass_gemm.prepare_active_range(*bounds) for bounds in band_ranges)
                       if band_ranges is not None and sum_layout == "axis" else (None, None))
        chi_tables = pass_arrays
        if jax.process_index() == 0 and not stream_pass:
            log.debug(f"Response direct stream: {len(subtile.passes)} row pass(es) of "
                  f"{subtile.rows} local rows, {subtile.chunk} node(s) per accumulate")
    elif kconv_serves:
        chi_kconv, chi_tables = _charge_stream_kconv(mesh_xy, grid, k_unfold_plan)
    if stream_pass is not None and not bank_carry or stream_pass is not None and photon is None and (
            subtile is None or not 0 <= int(stream_pass) < len(subtile.passes)):
        raise ValueError(f"GATE response_stream_pass: pass {stream_pass} needs the direct bank "
                         "carry on the row-pass engine (mathdx mode 11 from raw parents)")
    # A segment program serves every pass of its stream (the four-current
    # stream: of its family pair): the segment index is a runtime argument
    # after the carry.
    segment_index = stream_pass is not None
    # Trailing operands bound to the program (``_BoundTail``): the kconv tables.
    tail = (kconv_arrays if photon_kconvs is not None else chi_tables)
    tail_specs = (kconv_specs if photon_kconvs is not None else
                  None if chi_tables is None else
                  tuple(a.sharding.spec for a in chi_tables))
    def _finish(value):
        value = chi_fftn(value)
        if negate_full_q is None:
            return value
        # Physical orientation on the full grid: the finished row q is the
        # transform's row -q (see the docstring); q is unsharded here.
        return jnp.take(value, jnp.asarray(negate_full_q), axis=0)

    from distrib_la import cuda_lhs_jit
    _use_lhs = (sum_layout == "face"
                or (not direct_subtile and photon is None and layout == "face"))
    _frac_jit = (partial(cuda_lhs_jit, mesh_xy) if _use_lhs else jax.jit)

    @partial(
        _frac_jit,
        in_shardings=(
            rep1, rep0,
            mun_input, nmu_input,
            rep2, rep2, rep2, rep0,
        ) + ((rep0,) if node_poly else ())
          + ((selected_shard,) if bank_carry else ())
          + ((rep0,) if segment_index else ())
          + (() if tail is None else
             (tuple(NamedSharding(mesh_xy, spec) for spec in tail_specs),)),
        donate_argnums=(9 if node_poly else 8,) if bank_carry else (),
        out_shardings=(tuple(chi_R_shard for _ in range(n_out))
                       if selected_q is None else selected_shard),
    )
    def integrate(
        time_nodes,
        projection_rows,
        psi_mun,
        psi_nmu,
        enk_full,
        occ_f,
        occ_u,
        energy_reference,
        *carry,
    ):
        # The caller supplies occ and 1-occ after support masking; do not invert again.
        n_mu = ((psi_mun.shape[3] if left_is_nmu else psi_mun.shape[2]) if photon is None
                else photon.packed_layout.packed_extent)
        q_count = nk if selected_q is None else len(selected_q)
        # Selected rows accumulate in the output order (``rows``); a full
        # grid accumulates R-space correlations, converted when finished.
        n_acc = n_mu if photon is None or selected_q is None else n_rmu
        zero = jax.lax.with_sharding_constraint(
            jnp.zeros((q_count, n_acc, n_acc), dtype=jnp.complex128),
            chi_R_shard,
        )
        initial = (tuple(zero for _ in range(n_out)) if selected_q is None
                   else jax.lax.with_sharding_constraint(
                       jnp.broadcast_to(zero, (n_out,) + zero.shape),
                       selected_shard))
        poly = None
        if node_poly:
            poly, carry = carry[0], carry[1:]
        # The placed kconv tables are the last operand (``_BoundTail``).
        chi_load = None
        if tail is not None:
            carry, tables = carry[:-1], carry[-1]
        if photon_kconvs is None and chi_tables is not None:
            chi_load = tables
        pass_index = None
        if segment_index:
            # One program for every segment: the pass is a runtime index.
            carry, pass_index = carry[:-1], carry[-1]
        if bank_carry:
            initial = carry[0]

        # Direct nodes carry complex times: the antiunitary partner is the
        # conjugate-face GEMM at every node, decided at trace time, so no
        # Green build waits on a host-read predicate inside the node loop.
        direct = pair_mode == "direct"
        # Direct band weights as one [n, nk, nb] row per node (the exact moments).
        per_node = direct and (occ_f.ndim == 3 or poly is not None)

        def oriented(weight, t):
            """The (weight, time) the Green is built at: conjugated for the physical orientation."""
            return (jnp.conj(weight), jnp.conj(t)) if physical else (weight, t)

        def green_k(weight, t, ref, *, current=False):
            # Incumbent: conj(G(w, t)) = G(conj w, conj t)^T. Physical: G(conj w, conj t).
            weight, t = oriented(weight, t)
            g = build_G_tau(psi_mun, psi_nmu, enk_full, t, e_ref=ref,
                            band_weight=weight, layout=layout,
                            gemm=g_plan, k_unfold_plan=k_unfold_plan,
                            prepared_active_gemm=active_gemms[int(current)],
                            real_weights=False if direct else None,
                            left_is_nmu=left_is_nmu)
            g = g if physical else jnp.conj(g)
            return jax.lax.with_sharding_constraint(g, G_shard)

        def spin_correlation(lower_weight, lower_time, lower_ref,
                             upper_weight, upper_time, upper_ref):
            """Exact spin trace of one charge Green pair (four-current: :func:`photon_subtiles`)."""
            gf = G_fftn(green_k(lower_weight, lower_time, lower_ref))
            # Finish the lower Green before building upper parent buffers.
            gf, next_weight = jax.lax.optimization_barrier((gf, upper_weight))
            gu = G_fftn(green_k(next_weight, upper_time, upper_ref, current=True))
            # Centroid-major Greens (R, mu, a, nu, b): trace the spin
            # pairs elementwise in mu, nu.
            return jax.lax.with_sharding_constraint(
                jnp.einsum("Rmanb,Rmanb->Rmn", gu, gf.conj()), chi_R_shard)

        QUADRANTS = ((0, 0), (0, 1), (1, 0), (1, 1))

        def photon_planes(acc, pair, loads, live, parent, lower_w, upper_w, lower_time, lower_ref,
                          upper_time, upper_ref):
            """A family pair's channel planes in R on a window, accumulated in ``acc``.

            ``loads[(h, g)]`` are the quadrant kconv calls' tables cut to the window
            and ``live`` its live rows (empty when one window holds every row).

            Each lower quadrant ``(h, g)`` meets the upper quadrant
            ``(h, g) ^ flip`` (a current vertex exchanges the halves);
            ``parent(weight, t, ref, halves, current)`` builds one quadrant's
            parent Green.  One quadrant's Green pair is live at a time: both
            builds wait for the previous quadrant's kconv call.  The kconv call reads
            ``G' = ifftn_k`` of the unfolded Greens, so its plane is
            ``v(R) = conj(A(-R))`` and ``FT[A](q) = conj(FT[v](q))``.
            """
            flip = tuple(int(f == 1) for f in pair)
            for h, g in QUADRANTS:
                acc, lower_w, upper_w = jax.lax.optimization_barrier((acc, lower_w, upper_w))
                lower = parent(lower_w, lower_time, lower_ref, (h, g), False)
                upper = parent(upper_w, upper_time, upper_ref, (h ^ flip[0], g ^ flip[1]), True)
                partners = (() if lower.transpose is None and upper.transpose is None
                            else (lower.partner(), upper.partner()))
                acc = photon_kconvs[(pair, (h, g))][0](acc, lower.G, upper.G, *partners,
                                                      load=loads[(h, g)], **live)
            return acc

        def photon_subtiles(carry, weights, count, orientations):
            """A four-current node rule on every family pair's row passes (``gw.subtile_stream``).

            ``orientations(time, *band)`` lists a node's Green pairs ``(lower
            weight, lower time, lower reference, upper weight, upper time,
            upper reference)`` (``band``: the node's own band weights when
            they are per node, the exact moments); ``weights``
            ``[2·len(orientations), n_out, n]`` weight each pair's
            ``conj FT[A](q)`` and ``FT[A](-q)`` rows, in that order.
            Per family pair and pass, a node's planes: the pair's quadrant
            Greens on the pass's band-complete ψ rows of the left family and
            the right family's band-complete columns (one local GEMM each over
            the active bands, plus the antiunitary partners), the kconv calls on
            the pass (:func:`photon_planes`), each channel plane's transform
            and its two kept rows.  The engine adds them into their blocks of
            the packed carry.
            """
            from .greens_function_kernel import green_right_operand
            from .photon_layout import FAMILY_PAIRS
            from .subtile_stream import band_complete, stream_passes, window_load, window_rows
            faces = tuple(band_complete(psi_mun[f], psi_nmu[f], mesh_xy)
                          if sum_layout == "axis" else (psi_mun[f], psi_nmu[f]) for f in (0, 1))
            # Each family's right operands, one per Dirac half, formed once per
            # dispatch. In face layout, pass raw 4-D half slices so panel_matmul
            # conjugates and merges spin per band panel instead of upfront.
            rights = tuple(
                tuple(
                    (green_right_operand(jax.lax.slice_in_dim(faces[f][1], 2 * g, 2 * g + 2, axis=2))
                     if sum_layout == "axis"
                     else jax.lax.slice_in_dim(faces[f][1], 2 * g, 2 * g + 2, axis=2))
                    for g in (0, 1)
                )
                for f in (0, 1)
            )
            px = int(mesh_xy.shape["x"])
            # A segment index counts the passes of every family pair in turn.
            first = np.cumsum([0] + [len(plan.passes) for plan in photon_plans])
            for i_pair, (pair, plan) in enumerate(zip(FAMILY_PAIRS, photon_plans)):
                L, R = pair
                if stream_pass is not None and int(stream_pass) != i_pair:
                    continue
                keys = photon_kconvs[(pair, (0, 0))][1]
                right_extent = photon.packed_layout.carrier_extent(keys[0][1])
                rows_w = int(plan.rows)

                def prepare(window, pair=pair, L=L, rows_w=rows_w):
                    """A window's left ψ rows, cut quadrant tables and live rows, once per pass."""
                    loads = {hg: DeviceLoadTables(*(tables[i] for i in kconv_index[(pair, hg)]))
                             for hg in QUADRANTS}
                    if window is None:
                        return faces[L][0], loads, {}
                    s, lo, hi = window
                    return (window_rows(faces[L][0], mesh_xy, s, rows_w, axis=2,
                                        spec=P(None, None, "x", None if sum_layout == "axis" else "y")),
                            {hg: window_load(load, mesh_xy, s, lo, hi, rows_w, 2)
                             for hg, load in loads.items()},
                            dict(live=jnp.stack([lo, hi]).astype(jnp.int32)))

                def node_rows(ops, index, i_pair=i_pair, pair=pair, keys=keys,
                              right_extent=right_extent, L=L, R=R, rows_w=rows_w):
                    left_rows, loads, live = ops
                    if per_node:
                        # A per-node band weight row, read behind the barrier as the charge stream's.
                        time, *band = jax.lax.optimization_barrier(
                            (time_nodes[index], *node_band_weights(index)))
                    else:
                        time, band = jax.lax.optimization_barrier(time_nodes[index]), ()

                    def parent(weight, t, ref, halves, current):
                        left = jax.lax.slice_in_dim(left_rows, 2 * halves[0], 2 * halves[0] + 2,
                                                    axis=1)
                        weight, t = oriented(weight, t)
                        return build_G_tau(left,
                                           rights[R][halves[1]] if sum_layout == "face" else None,
                                           enk_full, t, e_ref=ref,
                                           band_weight=weight, layout=sum_layout,
                                           gemm=photon_gemms[i_pair],
                                           k_unfold_plan=half_plans[L], unfold=False,
                                           prepared_active_gemm=photon_active[i_pair][int(current)],
                                           band_range=(band_ranges[int(current)]
                                               if sum_layout == "face" and band_ranges is not None else None),
                                           real_weights=False,
                                           right=rights[R][halves[1]] if sum_layout == "axis" else None)
                    planes = [[] for _ in keys]
                    for lw, lt, lref, uw, ut, uref in orientations(time, *band):
                        # One orientation's planes are live at a time.
                        planes, lw, uw = jax.lax.optimization_barrier((planes, lw, uw))
                        acc = jax.lax.with_sharding_constraint(
                            jnp.zeros((len(keys), nk, px * rows_w, right_extent), jnp.complex128),
                            selected_shard)
                        acc = photon_planes(acc, pair, loads, live, parent, lw, uw, lt, lref,
                                            ut, uref)
                        for c in range(len(keys)):
                            # One channel plane's transform is live at a time.
                            acc, planes = jax.lax.optimization_barrier((acc, planes))
                            value = chi_fftn(acc[c])
                            planes[c] += [jnp.conj(jnp.take(value, jnp.asarray(gather_q), axis=0)),
                                          jnp.take(value, jnp.asarray(reverse_q), axis=0)]
                    return jax.lax.with_sharding_constraint(
                        jnp.stack([jnp.stack(rows) for rows in planes]), plane_shard)
                carry = stream_passes(carry, mesh=mesh_xy, plan=plan, weights=weights,
                                      count=count, node_rows=node_rows, prepare=prepare,
                                      only=None if pass_index is None else pass_index - first[i_pair])
            return carry

        def photon_stream(carry):
            """This call's four-current rule (``pair_mode``) on the sub-tile engine, packed carry.

            Each mode's contribution is a fixed combination of a Green pair's
            rows ``r0 = conj FT[A](q)`` and ``r1 = FT[A](-q)``: direct ``w_f r0 +
            w_r r1``; retarded ``-i P (r0 - r1)``; KMS static ``-P (r0 + r1)``;
            Laplace, over the two occupation orientations ``i`` with ``s_0 = 1,
            s_1 = -1``, ``sum_i [P_even s_i (r0 + r1) + P_odd (r0 - r1)]``.  The
            carry crosses to the canonical layout once.
            """
            from .photon_layout import photon_carry_order
            if pair_mode == "direct":
                # Shared band weights, or the node's row of a per-node stack (the exact moments).
                weights = projection_rows
                orientations = lambda t, lower=occ_f, upper=occ_u: ((
                    lower, -t, energy_reference[0], upper, jnp.conj(t), energy_reference[1]),)
            elif pair_mode == "retarded":
                weights = jnp.stack((-1j * projection_rows, 1j * projection_rows))
                orientations = lambda t: ((occ_f, -1j * t, energy_reference,
                                           occ_u, -1j * t, energy_reference),)
            elif pair_mode == "kms_static":
                weights = jnp.stack((-projection_rows, -projection_rows))

                def orientations(t):
                    lower, upper, mu = kms_weights(t)
                    return ((lower, 0., mu, upper, 0., mu),)
            else:
                half = projection_rows.shape[0] // 2
                even, odd = projection_rows[:half], projection_rows[half:]
                weights = jnp.stack((even + odd, even - odd, odd - even, -even - odd))
                orientations = lambda t: tuple((occ_f[i], -t, energy_reference[0],
                                                occ_u[i], t, energy_reference[1]) for i in (0, 1))
            # The live node prefix read from the weights, as the direct rule's:
            # a traced count keeps every pass a loop, so XLA cannot inline
            # all passes of a short rule and hold their live sets at once.
            live = jnp.any(weights != 0, axis=(0, 1))
            count = jnp.max(jnp.where(live, jnp.arange(live.shape[0]) + 1, 0))
            if stream_pass is not None:
                # One segment of the packed carry; the streamed bank reorders on read.
                return photon_subtiles(carry, weights.astype(jnp.complex128), count, orientations)
            packed = photon_subtiles(photon_carry_order(carry, photon, mesh_xy, to_packed=True),
                                     weights.astype(jnp.complex128), count, orientations)
            return photon_carry_order(packed, photon, mesh_xy, to_packed=False)

        def retarded_correlation(time, lower=occ_f, upper=occ_u, reference=energy_reference):
            tau = jnp.asarray(1j, dtype=jnp.complex128) * time
            return spin_correlation(lower, -tau, reference, upper, -tau, reference)

        def laplace_correlation(time, occ_f, occ_u, energy_reference):
            """Remote cell: even (forward - reverse) and odd (forward + reverse) rows.

            forward = f_lower u_upper and reverse = f_upper u_lower pairs, each
            P e^{-Delta t}. The even kernel d/(d^2-z^2) weights forward - reverse;
            the odd kernel z/(d^2-z^2) does not change sign with the transition
            energy, so it weights forward + reverse. Each side remains a
            one-particle correlation through the same Green/FFT owner.
            """
            # Accumulate the two occupation orientations sequentially. Four
            # simultaneously live full spin Green tensors exceed a P4 card on
            # the metallic photon bank. This loop performs the same four
            # Green builds/FFTs and keeps only one pair plus two scalar-spin
            # contractions alive; it adds no nodes or transforms.
            initial = jax.lax.with_sharding_constraint(
                jnp.zeros((nk, n_mu, n_mu), jnp.complex128), chi_R_shard)
            idx_tbl = jax.lax.optimization_barrier(jnp.arange(2, dtype=jnp.int32))

            def orientation(carry, index):
                sign = jnp.where(index == 0, 1.0, -1.0)
                carry, occ_f_i, occ_u_i, sign = jax.lax.optimization_barrier(
                    (carry, occ_f[index], occ_u[index], sign))
                value = spin_correlation(occ_f_i, -time, energy_reference[0],
                                         occ_u_i, time, energy_reference[1])
                even, odd = carry
                return (even + sign * value, odd + value), None

            result, _ = jax.lax.scan(orientation, (initial, initial), idx_tbl, unroll=1)
            return result


        def kms_weights(time):
            # The zero-Matsubara FD reference uses the SAME endpoint Green
            # builder and FFTs. Log weights are KMS-bounded even at a crossing;
            # no valence/conduction partition or gap enters this correlation.
            beta, mu = energy_reference
            eps = enk_full - mu
            lower = jnp.where(occ_f != 0,
                jnp.exp(eps*time-jnp.logaddexp(0., beta*eps)), 0.)
            upper = jnp.where(occ_u != 0,
                jnp.exp(-eps*time-jnp.logaddexp(0., -beta*eps)), 0.)
            return lower, upper, mu

        def kms_static_correlation(time):
            lower, upper, mu = kms_weights(time)
            return spin_correlation(lower, 0., mu, upper, 0., mu)

        def rows(value, q):
            """The q rows of a transformed charge correlation."""
            return jnp.take(value, jnp.asarray(q), axis=0)

        both_q = (None if gather_q is None else
                  np.concatenate([np.asarray(gather_q, np.int32), np.asarray(reverse_q, np.int32)]))

        def charge_q_rows(kconv, lower, upper, partners, acc_shape, **kw):
            """The node's (gather_q, reverse_q) rows of FT_k[v] from one mode-11 call.

            Where the call stores q rows itself (``kconv.q_store``: CUDA fused single arm) it
            returns them bit for bit as the accumulate on zeros, ``chi_fftn`` and the row
            gather, with no full-k accumulator; otherwise exactly those three steps.
            """
            ones = jnp.ones((1,), jnp.complex128)
            if both_q is not None and getattr(kconv, "q_store", False):
                sel = kconv(None, lower.G, upper.G, ones, *partners, rows=both_q, **kw)[0]
                return sel[:len(gather_q)], sel[len(gather_q):]
            zero = jax.lax.with_sharding_constraint(jnp.zeros(acc_shape, jnp.complex128), selected_shard)
            value = chi_fftn(kconv(zero, lower.G, upper.G, ones, *partners, **kw)[0])
            return rows(value, gather_q), rows(value, reverse_q)

        def selected(value):
            return rows(chi_fftn(value), gather_q)

        def add_laplace(accumulators, even, odd, projection):
            contribution = selected(even + jnp.conj(even))
            if pair_mode == "laplace_ordered" or (pair_mode == "windowed" and physical):
                half = projection.shape[0] // 2
                return accumulate_selected(
                    accumulate_selected(accumulators, contribution, projection[:half]),
                    selected(odd - jnp.conj(odd)), projection[half:])
            return accumulate_selected(accumulators, contribution, projection)

        def window_body(accumulators, node):
            time, projection, window = jax.lax.optimization_barrier(node)
            lower, upper, refs = occ_f[window], occ_u[window], energy_reference[window]
            # Build one Green pair outside the contour branch. Forward/reverse
            # Laplace orientations are separate nodes, with signed projections.
            value = spin_correlation(lower, time[0], refs[0], upper, time[1], refs[1])

            def crossing(_):
                return accumulate_selected(accumulators,
                    selected(-1j * (value - jnp.conj(value))), projection[:n_out])

            def remote(_):
                return add_laplace(accumulators, value, value, projection)

            return jax.lax.cond(window == 0, crossing, remote, None), None

        def correlation_rows(lower_weight, lower_time, lower_ref,
                             upper_weight, upper_time, upper_ref):
            """One node's forward and reverse rows through mathdx mode 11.

            Mode 11 returns ``v = sum_ab conj(Gu'_ab) Gf'_ab`` from the raw
            parents (``G' = ifftn_k`` of the typed unfold), which is the
            incumbent A(t) itself.  The physical A(R) = conj(v(-R)), since
            ``fftn(G)(R) = ifftn(G)(-R)``; its q transform is conj(FT[v](q)),
            so the conjugation moves from the reverse rows to the forward rows.
            """
            def parent(weight, t, ref, current):
                weight, t = oriented(weight, t)
                return build_G_tau(psi_mun, psi_nmu, enk_full, t, e_ref=ref,
                                   band_weight=weight, layout=layout, gemm=g_plan,
                                   k_unfold_plan=k_unfold_plan, unfold=False,
                                   prepared_active_gemm=active_gemms[int(current)],
                                   real_weights=False, left_is_nmu=left_is_nmu)
            lower = parent(lower_weight, lower_time, lower_ref, False)
            upper = parent(upper_weight, upper_time, upper_ref, True)
            partners = (() if lower.conj_partner and upper.conj_partner
                        else (lower.partner(), upper.partner()))
            ahead, behind = charge_q_rows(chi_kconv, lower, upper, partners,
                                          (1, nk, n_mu, n_mu), load=chi_load)
            return (jnp.conj(ahead), behind) if physical else (ahead, jnp.conj(behind))

        def direct_node(index, accumulators):
            # ONE Green pair A(t)=Gu(t) conj(Gf(conj(t))) per node serves
            # both orientations: the reverse product at time conj(t) is
            # conj(A(t)), read from the -q rows of the same transform.
            # green_k owns its own physical/incumbent conjugation.
            # The node's inputs are read from the loop counter once, here, and
            # held behind a barrier. XLA's post-scheduling rematerialization
            # otherwise may clone a counter-indexed slice AFTER the body's
            # in-place counter increment (same buffer), so it reads node
            # index+1: under the latency-hiding schedule the reverse weights
            # did (Fe 8^3 P4, Gram min -16.1). A barrier output is an indirect
            # use, which remat does not clone.
            time, forward, reverse, lower_w, upper_w = jax.lax.optimization_barrier((
                time_nodes[index],
                jax.lax.dynamic_index_in_dim(projection_rows[0], index, axis=1, keepdims=False),
                jax.lax.dynamic_index_in_dim(projection_rows[1], index, axis=1, keepdims=False),
                *node_band_weights(index)))
            value = chi_fftn(spin_correlation(lower_w, -time, energy_reference[0],
                upper_w, jnp.conj(time), energy_reference[1]))
            ahead, behind = rows(value, gather_q), jnp.conj(rows(value, reverse_q))
            accumulators = accumulate_selected(accumulators, ahead, forward)
            return accumulate_selected(accumulators, behind, reverse)

        def node_band_weights(index):
            """A direct node's (lower, upper) band weights: shared ``[nk, nb]``,
            polynomial-weighted per node (shared frequency + exact moment program),
            or the node's row of a per-node ``[n, nk, nb]`` stack."""
            if poly is not None:
                pf = jax.lax.dynamic_index_in_dim(poly[0], index, axis=1, keepdims=False)
                pu = jax.lax.dynamic_index_in_dim(poly[1], index, axis=1, keepdims=False)
                el = enk_full - energy_reference[0]
                eu = enk_full - energy_reference[1]
                return (
                    occ_f * (pf[0] + el * (pf[1] + el * (pf[2] + el * pf[3]))),
                    occ_u * (pu[0] + eu * (pu[1] + eu * (pu[2] + eu * pu[3]))),
                )
            return tuple(w if w.ndim == 2 else
                         jax.lax.dynamic_index_in_dim(w, index, axis=0, keepdims=False)
                         for w in (occ_f, occ_u))

        def live_count():
            live = (jnp.any(projection_rows[0] != 0, axis=0)
                    | jnp.any(projection_rows[1] != 0, axis=0))
            return jnp.max(jnp.where(live, jnp.arange(live.shape[0]) + 1, 0))

        def direct_subtiles(accumulators):
            """The rule on every row pass (``gw.subtile_stream.stream_passes``).

            A node's pass rows: the parent Green pair on the pass's ψ rows
            (one local GEMM each, plus the antiunitary partners), mode 11 on
            the pass, the transform and its q and -q rows, oriented as
            :func:`correlation_rows`.
            """
            from .greens_function_kernel import green_right_operand
            from .subtile_stream import (band_complete, stream_passes, window_load,
                                         window_mun_rows_from_nmu, window_rows)
            rows_all, cols_all = (
                band_complete(psi_mun, psi_nmu, mesh_xy, input_layout=layout, left_is_nmu=left_is_nmu)
                if sum_layout == "axis" else (psi_mun, psi_nmu)
            )
            # In axis layout pre-form the conjugated right operand once; in face
            # layout borrow cols_all directly via panel_matmul's face_raw_b+conj_b
            # path (zero +F/P copy).
            right = green_right_operand(cols_all) if sum_layout == "axis" else None
            px, R = int(mesh_xy.shape["x"]), int(subtile.rows)

            def prepare(window):
                """A window's ψ rows, cut tables and live rows, formed once per pass."""
                if window is None:
                    return (rows_all, DeviceLoadTables(*chi_load), {},
                            bool(left_is_nmu and sum_layout == "face"))
                s, lo, hi = window
                if left_is_nmu and sum_layout == "face":
                    win_rows = window_mun_rows_from_nmu(rows_all, mesh_xy, s, R, input_layout=layout)
                else:
                    win_rows = window_rows(rows_all, mesh_xy, s, R, axis=2,
                                           spec=P(None, None, "x", None if sum_layout == "axis" else "y"))
                return (win_rows,
                        window_load(DeviceLoadTables(*chi_load), mesh_xy, s, lo, hi, R, ns),
                        dict(live=jnp.stack([lo, hi]).astype(jnp.int32)),
                        False)

            def node_rows(ops, index):
                psi_p, load, live, left_nmu_pass = ops
                time, lower_w, upper_w = jax.lax.optimization_barrier(
                    (time_nodes[index], *node_band_weights(index)))

                def parent(weight, t, ref, current):
                    weight, t = oriented(weight, t)
                    return build_G_tau(psi_p,
                                       cols_all if sum_layout == "face" else None,
                                       enk_full, t, e_ref=ref,
                                       band_weight=weight, layout=sum_layout, gemm=pass_gemm,
                                       k_unfold_plan=k_unfold_plan, unfold=False,
                                       prepared_active_gemm=pass_active[int(current)],
                                       band_range=(band_ranges[int(current)]
                                           if sum_layout == "face" and band_ranges is not None else None),
                                       real_weights=False, right=right,
                                       left_is_nmu=left_nmu_pass)
                lower = parent(lower_w, -time, energy_reference[0], False)
                upper = parent(upper_w, jnp.conj(time), energy_reference[1], True)
                partners = (() if lower.conj_partner and upper.conj_partner
                            else (lower.partner(), upper.partner()))
                # A window's rows outside its live rows add nothing (mode 11's live).
                ahead, behind = charge_q_rows(pass_kconv, lower, upper, partners,
                                              (1, nk, px * R, n_mu), load=load, **live)
                ahead, behind = ((jnp.conj(ahead), behind) if physical
                                 else (ahead, jnp.conj(behind)))
                return jax.lax.with_sharding_constraint(jnp.stack([ahead, behind])[None],
                                                        plane_shard)
            return stream_passes(accumulators, mesh=mesh_xy, plan=subtile, weights=projection_rows,
                                 count=live_count(), node_rows=node_rows, prepare=prepare,
                                 only=pass_index)

        def direct_stream(accumulators):
            # The rule is padded to RESPONSE_NODE_CAPACITY slots with zero
            # weights at the end. Loop over the live prefix only, with the
            # accumulator as a plain loop carry: a lax.cond skip that carried
            # the donated bank accumulator made XLA copy it twice per slot,
            # padded slots included (Fe 4^3 bispinor: 768 copies of 2.89
            # GB/rank, 3.2 s per bank; lane MAUD, 2026-09-25). A zero-weight
            # node inside the prefix adds exact zeros.
            count = live_count()
            _, accumulators = jax.lax.while_loop(
                lambda state: state[0] < count,
                lambda state: (state[0] + 1, direct_node(state[0], state[1])),
                (jnp.zeros((), count.dtype), accumulators))
            return accumulators

        def body(accumulators, node):
            time, projection = jax.lax.optimization_barrier(node)
            if chi_kconv is not None:
                if pair_mode == "retarded":
                    tau = -jnp.asarray(1j, jnp.complex128) * time
                    ahead, behind = correlation_rows(occ_f, tau, energy_reference,
                                                    occ_u, tau, energy_reference)
                    contribution = -1j * (ahead - behind)
                else:
                    lower, upper, mu = kms_weights(time)
                    ahead, behind = correlation_rows(lower, 0., mu, upper, 0., mu)
                    contribution = -(ahead + behind)
                return accumulate_selected(accumulators, contribution, projection), None
            if pair_mode == "retarded":
                A_R = retarded_correlation(time)
            elif pair_mode == "kms_static":
                A_R = kms_static_correlation(time)
            else:
                even, odd = laplace_correlation(time, occ_f, occ_u, energy_reference)
                return add_laplace(accumulators, even, odd, projection), None
            if selected_q is not None:
                contribution = selected(-1j * (A_R - jnp.conj(A_R))
                    if pair_mode == "retarded" else -(A_R + jnp.conj(A_R)))
                return accumulate_selected(accumulators, contribution, projection), None
            reverse_R = jnp.conj(A_R)
            updated = tuple(
                accumulators[i]
                - 1j * projection[i] * A_R
                + 1j * projection[i] * reverse_R
                for i in range(n_out)
            )
            return updated, None

        if photon is not None:
            final_R = photon_stream(initial)
        elif pair_mode == "direct" and subtile is not None:
            final_R = direct_subtiles(initial)
        elif pair_mode == "direct":
            final_R = direct_stream(initial)
        else:
            nodes = ((time_nodes[0], projection_rows.T, time_nodes[1])
                     if pair_mode == "windowed" else (time_nodes, projection_rows.T))
            final_R, _ = jax.lax.scan(
                window_body if pair_mode == "windowed" else body,
                initial, nodes, unroll=1)
        if selected_q is None:
            return tuple(_finish(value) for value in final_R)
        if bank_carry:
            return final_R
        # Public bank order [parent, sample, mu_x, mu_y].
        return jnp.swapaxes(final_R, 0, 1)

    if tail is None:
        return integrate
    return _BoundTail(integrate, (tail,))


# ============================================================================
# Shared symmetric-H Dyson primitives & unified W solve (local / distributed)
# ============================================================================

def dyson_sym_wc(h, chi_raw, *, n: int, pref, mm, solve, eye=None):
    """Symmetric-root Dyson correlation ``W_c = H (I - X)^-1 X H``, ``X = pref * H chi H``.

    Preserves Hermiticity and low-eigenvalue accuracy on ill-conditioned PSD V
    (``cond(V) >= 1e8``, 2D slab / q=0 near-zero modes).
    """
    x = pref * mm(mm(h, chi_raw), h)
    ident = jnp.broadcast_to(jnp.eye(n, dtype=h.dtype) if eye is None else eye, x.shape)
    return mm(mm(h, solve(ident - x, x)), h)


def dyson_sym_pair(h, chi_raw, dchi_raw, *, n: int, pref, mm, solve, eye=None):
    """``(W_c, dW_c/ds = W (pref dchi) W)`` with ``W = W_c + H H``."""
    wc = dyson_sym_wc(h, chi_raw, n=n, pref=pref, mm=mm, solve=solve, eye=eye)
    w = wc + mm(h, h)
    return wc, mm(mm(w, pref * dchi_raw), w)


def _post_cusolvermp_lu_chunk_room(
    p,
    mesh_xy: Mesh,
    n_ext: int,
    tile_bytes: int,
    eff_qc: int,
    *,
    keep_v: bool = False,
    room_key: int | None = None,
) -> bool:
    """Shared cuSOLVERMp LU chunk-room negotiation for GN-PPM and Tangential 1-q Dyson."""
    if p.backend != "cusolvermp":
        return False
    from distrib_la import ROUTE_BATCH_RESHARD, lu_workspace_query
    from lxkit import memory as _mem
    route_for = getattr(p, "route_for", None)
    if route_for is not None and route_for((eff_qc, n_ext, n_ext), np.complex128) == ROUTE_BATCH_RESHARD:
        return False
    _has_donated_lu = False
    try:
        from distrib_la import has_target as _dla_has_target
        _has_donated_lu = bool(
            _dla_has_target("lorrax_cusolvermp_batched_solve_lu_rm_donated", "CUDA")
        )
    except Exception:
        _has_donated_lu = False
    rm_scratch = 0 if _has_donated_lu else (2 * tile_bytes)
    run_state = _mem.run()
    if run_state:
        live_free = int(_mem.room(bucketed=False))
        ctx_b = int(dyson_contexts("CUDA").fixed)
        if isinstance(run_state, dict):
            lim = run_state.get("limit")
            bud = run_state.get("budget")
        else:
            lim = getattr(run_state, "limit", None)
            bud = getattr(run_state, "budget", None)
        import os as _os
        try:
            _dev_stats = jax.local_devices()[0].memory_stats() or {}
        except Exception:
            _dev_stats = {}
        if _dev_stats:
            _is_bfc = bool(_mem.enforced(_dev_stats))
        else:
            _is_bfc = (
                (_os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default").strip().lower()
                in ("default", "bfc")
            )
        if _is_bfc:
            unres_ctx = ctx_b
        else:
            unres_ctx = (
                max(0, ctx_b - max(0, int(lim) - int(bud)))
                if (lim is not None and bud is not None) else 0
            )
        avail_room = max(
            0,
            live_free - (3 if keep_v else 2) * int(eff_qc) * tile_bytes - rm_scratch - unres_ctx,
        )
    elif room_key is not None:
        avail_room = max(0, int(room_key) - rm_scratch)
    else:
        return False

    def _q64(x: int) -> int:
        return 0 if x < (64 << 20) else (int(x) >> 26) << 26

    from common import collectives as _coll
    from runtime.aot_memory import agreed_chunk as _agreed_chunk
    try:
        avail_room = int(_agreed_chunk(int(avail_room)))
        hi_cap = _q64(avail_room)
        p.chunk_room(n_ext, n_ext, hi_cap)
        q_hi = int(lu_workspace_query(
            mesh_xy, n_ext, n_ext, np.complex128, hi_cap, p.budget_bytes))
        q_hi = int(np.max(_coll.all_gather_processes(np.asarray(q_hi, dtype=np.int64))))
        if q_hi > avail_room and hi_cap > 0:
            p.chunk_room(n_ext, n_ext, 0)
            base = int(lu_workspace_query(
                mesh_xy, n_ext, n_ext, np.complex128, 0, p.budget_bytes))
            base = int(np.max(_coll.all_gather_processes(np.asarray(base, dtype=np.int64))))
            cap = _q64(max(0, avail_room - base))
            if cap != 0:
                p.chunk_room(n_ext, n_ext, cap)
        return True
    except BaseException:
        p.chunk_room(n_ext, n_ext, None)
        raise


@lru_cache(maxsize=16)
def _sym_dyson_prep_1q_program(mesh_xy: Mesh, n_ext: int, donate_chi: bool = True):
    """Build ``(I - X, X)`` with ``X = pref * (H @ chi @ H)`` at 1-q on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.shard_map, mesh=mesh_xy, in_specs=P(None, "x", "y"),
             out_specs=P(None, "x", "y"), check_vma=False)
    def _eye_minus(prod):
        i0 = jax.lax.axis_index("x") * (n_ext // px)
        j0 = jax.lax.axis_index("y") * (n_ext // py)
        eye_tile = jnp.equal(
            i0 + jnp.arange(n_ext // px)[:, None],
            j0 + jnp.arange(n_ext // py)[None, :],
        ).astype(prod.dtype)
        return eye_tile[None, :, :] - prod

    @cuda_lhs_jit(
        mesh_xy,
        donate_argnums=(1,) if donate_chi else (),
        out_shardings=(nat, nat),
    )
    def _prep(h_1q, chi_1q, pref_s):
        hc = panel_matmul(h_1q, chi_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        x = pref_s * panel_matmul(hc, h_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        return _eye_minus(x), x

    return _prep


@lru_cache(maxsize=16)
def _sym_dyson_finish_wc_1q_program(mesh_xy: Mesh, n_ext: int):
    """Compute ``W_c = H @ Y @ H`` at 1-q on ``P(None, 'x', 'y')``, donating ``Y``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @cuda_lhs_jit(
        mesh_xy,
        donate_argnums=(1,),
        out_shardings=nat,
    )
    def _finish(h_1q, y_1q):
        hy = panel_matmul(h_1q, y_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        return panel_matmul(hy, h_1q, mesh=mesh_xy, panel_bytes=panel_cap)

    return _finish


@lru_cache(maxsize=16)
def _sym_dyson_add_hh_1q_program(mesh_xy: Mesh, n_ext: int, consume_h: bool = False):
    """Compute ``W = W_c + H @ H`` at 1-q on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @cuda_lhs_jit(
        mesh_xy,
        donate_argnums=(0,) if consume_h else (),
        out_shardings=nat,
    )
    def _add_hh(h_1q, wc_1q):
        return wc_1q + panel_matmul(h_1q, h_1q, mesh=mesh_xy, panel_bytes=panel_cap)

    return _add_hh


@lru_cache(maxsize=16)
def _sym_dyson_slope_1q_program(
    mesh_xy: Mesh, n_ext: int, donate_w: bool = True, donate_dchi: bool = True,
):
    """Compute ``dW_c/ds = W @ (pref * dchi) @ W`` at 1-q on ``P(None, 'x', 'y')``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    panel_cap = max(1, min(int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))
    donate = (0,) if donate_w else ((1,) if donate_dchi else ())

    @cuda_lhs_jit(mesh_xy, donate_argnums=donate, out_shardings=nat)
    def _slope(w_1q, dchi_1q, pref_s):
        wd = panel_matmul(w_1q, pref_s * dchi_1q, mesh=mesh_xy, panel_bytes=panel_cap)
        return panel_matmul(wd, w_1q, mesh=mesh_xy, panel_bytes=panel_cap)

    return _slope


def dyson_sym_slope_1q(
    h_1q,
    wc_1q,
    dchi_1q,
    *,
    n: int,
    pref: float,
    mesh_xy: Mesh,
    donate_dchi: bool = True,
    consume_h: bool = False,
):
    """1-q symmetric slope ``dW_c/ds = (W_c + H H) (pref dchi) (W_c + H H)`` at ``<= 3M``."""
    from common import collectives

    n_ext = int(n)
    rep0 = NamedSharding(mesh_xy, P())
    pref_d = device_put_process_local_cached(np.complex128(pref), rep0)
    w_1q = _sym_dyson_add_hh_1q_program(mesh_xy, n_ext, consume_h=bool(consume_h))(h_1q, wc_1q)
    if consume_h and w_1q is not h_1q:
        collectives.release_host_spill(h_1q)
    try:
        dwc = _sym_dyson_slope_1q_program(
            mesh_xy, n_ext, donate_w=True, donate_dchi=bool(donate_dchi),
        )(w_1q, dchi_1q, pref_d)
    except BaseException:
        collectives.release_host_spill(w_1q)
        if donate_dchi:
            collectives.release_host_spill(dchi_1q)
        raise
    if dwc is not w_1q:
        collectives.release_host_spill(w_1q)
    if donate_dchi and dwc is not dchi_1q:
        collectives.release_host_spill(dchi_1q)
    return dwc


def dyson_sym_1q_donated(
    h_1q,
    chi_1q,
    *,
    n: int,
    pref: float,
    mesh_xy: Mesh,
    dchi_1q=None,
    dchi_1q_fn=None,
    backend: str = "auto",
    batched_route: str = "auto",
    room: int | None = None,
    lu_plan=None,
    donate_chi: bool = True,
    donate_dchi: bool = True,
    consume_h: bool = False,
    post_chunk_room: bool = True,
):
    """Donated 1-q symmetric Dyson ``W_c`` (and optional ``dW_c/ds``) sharing cuSOLVERMp LU.

    Peak HBM during LU is ``3M + lu_ws`` on CUDA (``H`` + donated ``(A, B)``;
    ``dchi_1q_fn`` defers loading ``dchi`` until after ``W_c`` finishes), with
    safe fallback on ROCm/CPU/native/``batch_reshard`` via ``distrib_la.Plan.batched(..., donate=True)``.
    """
    from common import collectives
    from distrib_la import Plan as _DlaPlan, ROUTE_BATCH_RESHARD, plan as linalg_plan

    n_ext = int(n)
    if room is None:
        room_key = None
    else:
        r = int(room)
        room_key = r if r < (1 << 28) else (r >> 28) << 28
    eff_route = ROUTE_BATCH_RESHARD if str(backend) == "off" else str(batched_route)
    p = (
        lu_plan if lu_plan is not None else
        linalg_plan(
            "solve_lu", mesh_xy, backend=str(backend), n=n_ext,
            batched_route=eff_route, budget_bytes=room_key,
        )
    )
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    posted = (
        _post_cusolvermp_lu_chunk_room(
            p, mesh_xy, n_ext, tile_bytes, eff_qc=1, keep_v=True, room_key=room_key,
        )
        if post_chunk_room else False
    )
    rep0 = NamedSharding(mesh_xy, P())
    pref_d = device_put_process_local_cached(np.complex128(pref), rep0)
    need_slope = (dchi_1q is not None) or (dchi_1q_fn is not None)
    _batched_route_override = (
        ROUTE_BATCH_RESHARD if (isinstance(p, _DlaPlan) and p.is_native) else None
    )

    A_c = B_c = Y_c = wc_1q = w_1q = dchi_cur = dwc_1q = None
    try:
        A_c, B_c = _sym_dyson_prep_1q_program(
            mesh_xy, n_ext, donate_chi=bool(donate_chi),
        )(h_1q, chi_1q, pref_d)
        if donate_chi and A_c is not chi_1q and B_c is not chi_1q:
            collectives.release_host_spill(chi_1q)
        if isinstance(p, _DlaPlan):
            Y_c = p.batched(A_c, B_c, _route=_batched_route_override, donate=True)
        else:
            Y_c = p.batched(A_c, B_c)
        if Y_c is not A_c:
            collectives.release_host_spill(A_c)
        if Y_c is not B_c:
            collectives.release_host_spill(B_c)
        A_c = B_c = None

        wc_1q = _sym_dyson_finish_wc_1q_program(mesh_xy, n_ext)(h_1q, Y_c)
        if wc_1q is not Y_c:
            collectives.release_host_spill(Y_c)
        Y_c = None
        if consume_h and not need_slope and wc_1q is not h_1q:
            collectives.release_host_spill(h_1q)
        if not need_slope:
            out = wc_1q
            if posted and isinstance(out, jax.Array) and not out.is_deleted():
                jax.block_until_ready(out)
            return out

        w_1q = _sym_dyson_add_hh_1q_program(
            mesh_xy, n_ext, consume_h=bool(consume_h),
        )(h_1q, wc_1q)
        if consume_h and w_1q is not h_1q:
            collectives.release_host_spill(h_1q)
        dchi_cur = dchi_1q_fn() if dchi_1q_fn is not None else dchi_1q
        dwc_1q = _sym_dyson_slope_1q_program(
            mesh_xy, n_ext, donate_w=True, donate_dchi=bool(donate_dchi),
        )(w_1q, dchi_cur, pref_d)
        if dwc_1q is not w_1q:
            collectives.release_host_spill(w_1q)
        w_1q = None
        if donate_dchi and dwc_1q is not dchi_cur:
            collectives.release_host_spill(dchi_cur)
        dchi_cur = None
        if posted and isinstance(dwc_1q, jax.Array) and not dwc_1q.is_deleted():
            jax.block_until_ready(dwc_1q)
        return wc_1q, dwc_1q
    except BaseException:
        for _buf in (A_c, B_c, Y_c, wc_1q, w_1q, dwc_1q):
            collectives.release_host_spill(_buf)
        if dchi_cur is not None and (dchi_1q_fn is not None or donate_dchi):
            collectives.release_host_spill(dchi_cur)
        raise
    finally:
        if posted:
            p.chunk_room(n_ext, n_ext, None)


def dyson_sym_sweep_1q(
    h_source,
    chi_1q_fn,
    *,
    q_indices,
    n: int,
    pref: float,
    mesh_xy: Mesh,
    dchi_1q_fn=None,
    backend: str = "auto",
    batched_route: str = "auto",
    room: int | None = None,
    wfns=None,
    on_q_solved=None,
    donate_chi: bool = True,
    donate_dchi: bool = True,
    vacate_threshold: float = 0.85,
    _force_vacate: bool | None = None,
):
    """Run a 1-q donated symmetric Dyson sweep over ``q_indices`` with optional ``F``-vacation.

    Negotiates cuSOLVERMp LU chunk room ONCE for the entire sweep and vacates
    idle ``psi`` faces via :func:`gw.screening.vacate_psi_faces_for_class2`
    whenever ``F + 3M + lu_ws > 0.85 * budget``.  Returns stacked face arrays
    ``(wc_all, dwc_all)`` (or ``wc_all`` if ``dchi_1q_fn is None``), or ``None``
    when ``on_q_solved(pos, q, wc_1q, dwc_1q)`` consumes each 1-q slice directly.
    """
    from common import collectives
    from distrib_la import ROUTE_BATCH_RESHARD, lu_workspace_bytes, mesh_platform, plan as linalg_plan
    from .screening import psi_face_bytes_per_rank, vacate_psi_faces_for_class2
    from .v_source import VSource

    n_ext = int(n)
    q_list = [int(q) for q in q_indices]
    v_h = VSource.of(h_source)
    if room is None:
        room_key = None
    else:
        r = int(room)
        room_key = r if r < (1 << 28) else (r >> 28) << 28
    eff_route = ROUTE_BATCH_RESHARD if str(backend) == "off" else str(batched_route)
    p = linalg_plan(
        "solve_lu", mesh_xy, backend=str(backend), n=n_ext,
        batched_route=eff_route, budget_bytes=room_key,
    )
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    f_bytes = psi_face_bytes_per_rank(wfns, mesh_xy) if wfns is not None else 0.0
    lu_ws_est = (
        int(lu_workspace_bytes(mesh_xy, n_ext, np.complex128, p.budget_bytes))
        if p.backend == "cusolvermp" else 0
    )
    ctx_b = int(dyson_contexts(str(mesh_platform(mesh_xy))).fixed)
    est_peak_with_f = float(f_bytes) + 3.0 * float(tile_bytes) + float(lu_ws_est) + float(ctx_b)

    wc_parts: list = []
    dwc_parts: list = []
    last_out = None
    with vacate_psi_faces_for_class2(
        wfns, mesh_xy,
        estimated_peak_with_f=est_peak_with_f,
        stage_label="tangential 1-q symmetric Dyson",
        threshold=vacate_threshold,
        _force=_force_vacate,
    ):
        posted = _post_cusolvermp_lu_chunk_room(
            p, mesh_xy, n_ext, tile_bytes, eff_qc=1, keep_v=True, room_key=room_key,
        )
        n_q_list = len(q_list)
        try:
            with v_h.open_session(q_list):
                for pos, q in enumerate(q_list):
                    h_1q = v_h.read_1q(q, mesh_xy)
                    owns_h = not v_h.is_resident
                    chi_1q = None
                    try:
                        chi_1q = chi_1q_fn(pos, q)
                        dchi_loader = (
                            None if dchi_1q_fn is None
                            else (lambda _p=pos, _q=q: dchi_1q_fn(_p, _q))
                        )
                        res = dyson_sym_1q_donated(
                            h_1q, chi_1q, n=n_ext, pref=pref, mesh_xy=mesh_xy,
                            dchi_1q_fn=dchi_loader, lu_plan=p,
                            donate_chi=donate_chi, donate_dchi=donate_dchi,
                            consume_h=owns_h, post_chunk_room=False,
                        )
                    except BaseException:
                        if donate_chi and chi_1q is not None:
                            collectives.release_host_spill(chi_1q)
                        raise
                    finally:
                        if owns_h:
                            collectives.release_host_spill(h_1q)
                    last_out = res
                    if on_q_solved is not None:
                        if posted and pos == n_q_list - 1:
                            for _leaf in jax.tree.leaves(res):
                                if isinstance(_leaf, jax.Array) and not _leaf.is_deleted():
                                    jax.block_until_ready(_leaf)
                        if dchi_1q_fn is None:
                            on_q_solved(pos, q, res, None)
                        else:
                            on_q_solved(pos, q, res[0], res[1])
                    else:
                        if dchi_1q_fn is None:
                            wc_parts.append(res)
                        else:
                            wc_parts.append(res[0])
                            dwc_parts.append(res[1])
        except BaseException:
            for _buf in wc_parts:
                collectives.release_host_spill(_buf)
            for _buf in dwc_parts:
                collectives.release_host_spill(_buf)
            wc_parts.clear()
            dwc_parts.clear()
            raise
        finally:
            if posted:
                _active_exc = sys.exc_info()[1]
                try:
                    for _leaf in jax.tree.leaves(last_out):
                        if isinstance(_leaf, jax.Array) and not _leaf.is_deleted():
                            jax.block_until_ready(_leaf)
                    if wc_parts and isinstance(wc_parts[-1], jax.Array) and not wc_parts[-1].is_deleted():
                        jax.block_until_ready(wc_parts[-1])
                    if dwc_parts and isinstance(dwc_parts[-1], jax.Array) and not dwc_parts[-1].is_deleted():
                        jax.block_until_ready(dwc_parts[-1])
                except BaseException:
                    if _active_exc is None:
                        raise
                finally:
                    p.chunk_room(n_ext, n_ext, None)
    if on_q_solved is not None:
        return None
    if len(wc_parts) == 1:
        wc_all = wc_parts[0]
    else:
        wc_all = jnp.concatenate(wc_parts, axis=0)
        for _buf in wc_parts:
            collectives.release_host_spill(_buf)
    if dchi_1q_fn is None:
        return wc_all
    if len(dwc_parts) == 1:
        dwc_all = dwc_parts[0]
    else:
        dwc_all = jnp.concatenate(dwc_parts, axis=0)
        for _buf in dwc_parts:
            collectives.release_host_spill(_buf)
    return wc_all, dwc_all


def dyson_q_chunk(n: int, stack: int, ranks: int, budget: float | None = None,
                  *, contexts: float = 0.0, allocator_room: float | None = None) -> int:
    """Automatic q-chunk width ``c`` in ``[1, stack]`` for distributed-face Dyson.

    Row-major C++ ``lorrax_cusolvermp_batched_solve_lu_rm`` allocates only one
    1-q transpose scratch pair (``2 * M``) serially across ``q``, so chunk width
    ``c`` adds ``(2 * c + 2) * M`` working tiles (``A_c, B_c`` plus ``d_A_col,
    d_B_col``) beside resident ``V + W_acc`` (``2 * stack * M``), for a total of
    ``(2 * stack + 2 * c + 2) * M`` face bytes (``(4 * stack + 2) * M`` when
    unchunked).  Whenever full-stack working tiles fit within 40% of available
    room, run the full stack in one pass (``c == stack``).  Otherwise shrink
    ``c`` (down to ``1``) so ``(2 * stack + 2 * c + 2) * M`` stays within 40% of
    pool budget and ``(2 * c + 2) * M`` stays within 40% of ``allocator_room``
    when given.
    """
    stack = max(1, int(stack))
    if stack == 1 or (budget is None and allocator_room is None):
        return stack
    tile = 16.0 * int(n) * int(n) / max(1, int(ranks))
    c = stack
    if budget is not None:
        comfort = 0.40 * max(0.0, float(budget) - float(contexts))
        if (4.0 * stack + 2.0) * tile > comfort:
            extra = max(0.0, comfort - (2.0 * stack + 2.0) * tile)
            c = min(c, max(1, int(extra // max(1.0, 2.0 * tile))))
    if allocator_room is not None:
        comfort_alloc = 0.40 * max(0.0, float(allocator_room))
        if (2.0 * stack + 2.0) * tile > comfort_alloc:
            extra_alloc = max(0.0, comfort_alloc - 2.0 * tile)
            c = min(c, max(1, int(extra_alloc // max(1.0, 2.0 * tile))))
    return max(1, min(stack, int(c)))


#: When a single 1-q local shard (``1 * M``) meets or exceeds 512 MiB, drain
#: ``q - 1`` async D2H before issuing ``q`` H2D so multi-GB D2H and H2D bursts
#: never overlap inside PJRT's pinned host BFC pool.
_PINNED_BURST_FLUSH_BYTES = PINNED_BURST_FLUSH_BYTES


def _writer_d2h_done_on_submit(writer) -> bool:
    """Return True when ``writer.submit()`` finishes GPU D2H synchronously (host-only async I/O).

    Writers such as :meth:`file_io.slab_io.SlabIO.open_contig_writer`
    (and :class:`gw.gw_output.DirectW0SlabWriter` backed by ``SlabIO(..., async_contig=True)``)
    complete all GPU->host staging and free GPU buffers synchronously inside
    ``submit()``, leaving only pure host ``os.pwrite`` on a background thread.
    Flushing such writers before ``q + 1`` H2D or Dyson solve would serialize
    disk writes with compute for zero GPU/pinned-memory benefit; instead they
    drain only right before the next ``submit()`` and at loop end.
    """
    flag = getattr(writer, "d2h_done_on_submit", None)
    if flag is not None:
        return bool(flag)
    pw = getattr(writer, "_posix_writer", None)
    if pw is not None:
        return bool(getattr(pw, "d2h_done_on_submit", False))
    return False


def _run_1q_host_staged_dyson(
    V_flat,
    chi_flat,
    pref: jax.Array,
    *,
    solve_1q_fn,
    mesh_xy: Mesh,
    n_ext: int,
    v_slice_fn=None,
    on_q_solved=None,
    pass_v_to_callback: bool = False,
    out_host=None,
    release_v_on_consume: bool = False,
    release_chi_on_consume: bool = False,
    write_output: bool = True,
    async_writer=None,
    progress_title: str | None = None,
    donate_v: bool = False,
    sync_last_when_no_output: bool = False,
):
    """Unified 1-q host-staged Dyson executor shared by local and distributed solvers.

    Owns ``LoopProgress``, ``dyson.1q_{h2d,solve,d2h}`` timers, the PJRT
    pinned-burst flush guard (:data:`_PINNED_BURST_FLUSH_BYTES`), pipelined
    :class:`common.collectives.AsyncQHostWriter`, optional ``v_slice_fn(q)``
    1-q Coulomb provider, progressive ``V``/``chi`` host release, and
    exception-safe GPU cleanup.
    """
    import contextlib
    from common import collectives

    if not collectives.is_host_spill(chi_flat):
        raise ValueError(
            "_run_1q_host_staged_dyson requires host-staged chi0 (Tier 2); "
            "enter through solve_w for automatic promotion"
        )
    if (V_flat is None) == (v_slice_fn is None):
        raise ValueError(
            "_run_1q_host_staged_dyson requires exactly one of V_flat or v_slice_fn"
        )
    out_shape = tuple(int(s) for s in chi_flat.shape)
    nb = out_shape[0]
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))
    v_is_spill = (V_flat is not None) and collectives.is_host_spill(V_flat)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    shard_bytes = 16 * (int(n_ext) // px) * (int(n_ext) // py)

    out_spill = (
        out_host if out_host is not None else
        (collectives.allocate_q_host_spill(out_shape, np.complex128, nat)
         if write_output else None)
    )
    writer_cm = (
        contextlib.nullcontext(async_writer) if async_writer is not None
        else collectives.AsyncQHostWriter()
    )
    prog = None
    if progress_title and nb >= 1:
        from common.progress import LoopProgress
        prog = LoopProgress(
            nb, title=progress_title, item_name="q-point",
            max_updates=min(nb, 10), quiet_single=True,
        )
        prog.start()
    with writer_cm as writer:
        d2h_done_on_submit = _writer_d2h_done_on_submit(writer)
        # Drain q-1 async D2H BEFORE q H2D when 1*M >= 512 MiB (avoid overlapping
        # multi-GB D2H/H2D bursts in PJRT's pinned BFC pool) or when v_slice_fn
        # may run GPU work (e.g. unfold_isdf_operator) during 1-q V staging.
        # Skip BOTH pre-H2D and pre-solve flushes when the writer already completed
        # GPU D2H inside submit() (pure host os.pwrite overlaps q+1 H2D & Dyson,
        # flushing only right before the next submit() and at loop end).
        flush_before_h2d = (not d2h_done_on_submit) and (
            (shard_bytes >= _PINNED_BURST_FLUSH_BYTES) or (v_slice_fn is not None)
        )
        flush_before_solve = (not d2h_done_on_submit) and (not flush_before_h2d)
        try:
            chi_is_disk = collectives.is_disk_spill(chi_flat)
            if chi_is_disk and nb > 0:
                chi_flat.prefetch(0)
            for q0 in range(nb):
                q1 = q0 + 1
                if flush_before_h2d:
                    with timing.section("dyson.1q_d2h"):
                        writer.flush()
                V_c = None
                chi_c = None
                W_c = None
                owns_v_c = bool(v_slice_fn is not None or v_is_spill or donate_v)
                try:
                    with timing.section("dyson.1q_h2d"):
                        if v_slice_fn is not None:
                            V_c = v_slice_fn(q0)
                        elif v_is_spill:
                            V_c = collectives.slice_host_spill(V_flat, q0, q1)
                            if release_v_on_consume and collectives.is_q_spill(V_flat):
                                collectives.release_q_slice(V_flat, q0, q1)
                        elif donate_v:
                            V_c = jnp.copy(V_flat[q0:q1])
                        else:
                            V_c = V_flat[q0:q1]
                        chi_c = collectives.slice_host_spill(chi_flat, q0, q1)
                        if release_chi_on_consume and collectives.is_q_spill(chi_flat):
                            collectives.release_q_slice(chi_flat, q0, q1)
                        if chi_is_disk and q1 < nb:
                            chi_flat.prefetch(q1)
                    if flush_before_solve:
                        # Drain q0-1 async D2H BEFORE peak solve -> 0 B net peak increase.
                        with timing.section("dyson.1q_d2h"):
                            writer.flush()
                    with timing.section("dyson.1q_solve"):
                        W_c = solve_1q_fn(V_c, chi_c, pref)
                    if W_c is not chi_c:
                        collectives.release_host_spill(chi_c)
                    chi_c = None
                    if not pass_v_to_callback:
                        if owns_v_c and W_c is not V_c:
                            collectives.release_host_spill(V_c)
                        V_c = None
                    if on_q_solved is not None:
                        res = (
                            on_q_solved(q0, W_c, V_c) if pass_v_to_callback
                            else on_q_solved(q0, W_c)
                        )
                        if res is not None:
                            if res is not W_c:
                                collectives.release_host_spill(W_c)
                            W_c = res
                    if pass_v_to_callback:
                        if owns_v_c and W_c is not V_c:
                            collectives.release_host_spill(V_c)
                        V_c = None
                    if write_output and out_spill is not None:
                        with timing.section("dyson.1q_d2h"):
                            writer.submit(out_spill, q0, W_c, delete=True, overlap=True)
                    else:
                        if (sync_last_when_no_output and q0 == nb - 1
                                and not getattr(writer, "has_pending", bool(getattr(writer, "_pending", None)))):
                            if (isinstance(W_c, jax.Array)
                                    and not isinstance(W_c, jax.core.Tracer)
                                    and not W_c.is_deleted()):
                                jax.block_until_ready(W_c)
                            else:
                                # W_c was donated/deleted by on_q_solved; drain device stream cleanly.
                                jax.effects_barrier()
                        collectives.release_host_spill(W_c)
                    W_c = None
                except BaseException:
                    collectives.release_host_spill(W_c)
                    if owns_v_c:
                        collectives.release_host_spill(V_c)
                    collectives.release_host_spill(chi_c)
                    raise
                if prog is not None:
                    prog.step(
                        count=q1 - q0,
                        note=(f"q {q0 + 1}..{q1} / {nb}" if (q1 - q0) > 1 else None),
                    )
            with timing.section("dyson.1q_d2h"):
                writer.flush()
            if prog is not None:
                prog.finish()
        except BaseException:
            writer.discard()
            raise
    return out_spill


def _get_w_solve_fn(mesh_xy: Mesh, nq: int, n_rmu: int, n_rmu_logical: int, *,
                    mode: str, distrib_la_batched_route: str = "auto",
                    room: int | None = None, q_chunk: int | None = None):
    """Unified W = (I - pref·V·χ)⁻¹ V solve on ``P(None,'x','y')`` via ``distrib_la``.

    ``mode='local'`` runs 1-round face↔batch ``all_to_all`` staging (rounds of at
    most ``P`` parents = 1 whole matrix/rank/round when ``Q > P``) via
    :func:`distrib_la.local_batch` + :func:`distrib_la.solve_local`; ``mode='distributed'``
    builds ``A = I - pref·V·χ`` via :func:`distrib_la.panel_matmul` and solves via
    :func:`distrib_la.plan` (``solve_lu``, ``batched_route``), automatically chunking
    the ``q`` axis to ``q_chunk`` parents at a time when stacking all ``Q`` exceeds
    comfortable room.  Donates ``chi_flat``; never mutates ``V_flat``.
    See docs/theory/bispinor-gw.md#dyson.
    """
    n_ext = int(n_rmu)
    n_log = int(n_rmu_logical)
    if n_log > n_ext:
        raise ValueError(
            f"_get_w_solve_fn({mode}): n_rmu_logical={n_log} exceeds extent {n_ext}")
    if mode != "distributed" or room is None:
        room_key = None
    else:
        r = int(room)
        room_key = r if r < (1 << 28) else (r >> 28) << 28
    route_key = str(distrib_la_batched_route) if mode == "distributed" else ""
    qc_key = None if (mode != "distributed" or q_chunk is None) else max(1, int(q_chunk))
    cache_key = (mode, _mesh_key(mesh_xy), int(nq), n_ext, n_log, route_key, room_key, qc_key)
    hit = _w_solve_cache.get(cache_key)
    if hit is not None:
        return hit

    nat = NamedSharding(mesh_xy, P(None, 'x', 'y'))

    if mode == "local":
        from distrib_la import local_batch, solve_local

        def _local_dyson(V_b, chi_b):
            eye = jnp.eye(n_log, dtype=V_b.dtype)
            return solve_at_logical(
                lambda v, c: solve_local(eye - v @ c, v),
                n_log, (V_b, chi_b), pad_axes=(-2, -1))

        _run = local_batch(_local_dyson, mesh_xy, out_layout="face")
        ranks = int(mesh_xy.size)

        @partial(jax.jit, donate_argnums=(1,), out_shardings=nat)
        def _solve(V_flat: jax.Array, chi_flat: jax.Array, pref: jax.Array) -> jax.Array:
            nb = int(V_flat.shape[0])
            if nb <= ranks:
                return _run(V_flat, pref * chi_flat)
            # 1-round staging: at most P parents (1 whole matrix/rank) live per round.
            n_full, rem = divmod(nb, ranks)
            W_acc = chi_flat

            def _round(r, acc):
                s = r * ranks
                V_r = jax.lax.dynamic_slice_in_dim(V_flat, s, ranks, axis=0)
                chi_r = jax.lax.dynamic_slice_in_dim(acc, s, ranks, axis=0)
                W_r = _run(V_r, pref * chi_r)
                return jax.lax.dynamic_update_slice_in_dim(acc, W_r, s, axis=0)

            W_acc = jax.lax.fori_loop(0, n_full, _round, W_acc)
            if rem > 0:
                W_acc, V_flat = jax.lax.optimization_barrier((W_acc, V_flat))
                W_tail = _run(V_flat[n_full * ranks:], pref * W_acc[n_full * ranks:])
                W_acc = W_acc.at[n_full * ranks:].set(W_tail)
            return W_acc

        _w_solve_cache[cache_key] = _solve
        return _solve

    from jax import shard_map
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import panel_matmul, plan as linalg_plan

    p = linalg_plan(
        "solve_lu", mesh_xy, backend="distributed", n=n_ext,
        batched_route=distrib_la_batched_route, budget_bytes=room_key)
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)

    def _logical_tile(A_loc):
        if n_log == n_ext:
            return A_loc
        i0 = jax.lax.axis_index('x') * (n_ext // px)
        j0 = jax.lax.axis_index('y') * (n_ext // py)
        logical = jnp.logical_and(
            i0 + jnp.arange(n_ext // px)[:, None] < n_log,
            j0 + jnp.arange(n_ext // py)[None, :] < n_log)
        return jnp.where(logical[None, :, :], A_loc, jnp.zeros((), dtype=A_loc.dtype))

    @partial(shard_map, mesh=mesh_xy, in_specs=P(None, 'x', 'y'),
             out_specs=P(None, 'x', 'y'), check_vma=False)
    def _mask_face(value):
        return _logical_tile(value)

    @partial(shard_map, mesh=mesh_xy, in_specs=P(None, 'x', 'y'),
             out_specs=P(None, 'x', 'y'), check_vma=False)
    def _identity_minus(prod):
        i0 = jax.lax.axis_index('x') * (n_ext // px)
        j0 = jax.lax.axis_index('y') * (n_ext // py)
        eye_tile = jnp.equal(
            i0 + jnp.arange(n_ext // px)[:, None],
            j0 + jnp.arange(n_ext // py)[None, :]).astype(prod.dtype)
        return eye_tile[None, :, :] - prod

    def _ab_from_slices(V_c, chi_c, pref, width):
        V_m = _mask_face(V_c)
        chi_m = _mask_face(pref * chi_c)
        panel_cap = max(1, min(int(width) * int(tile_bytes), 256 << 20))
        prod = panel_matmul(V_m, chi_m, mesh=mesh_xy, panel_bytes=panel_cap)
        # Fresh RHS buffer (never alias caller's V_flat — p.batched donates A & B).
        B = jnp.copy(V_m) if n_log == n_ext else V_m
        return _identity_minus(prod), B

    from distrib_la import cuda_lhs_jit

    @cuda_lhs_jit(mesh_xy, donate_argnums=(1,), out_shardings=(nat, nat))
    def _prepare_ab(V_flat, chi_flat, pref):
        return _ab_from_slices(V_flat, chi_flat, pref, int(V_flat.shape[0]))

    chunk_prep_cache: dict = {}
    chunk_write_cache: dict = {}

    def _chunk_prep(width: int):
        fn = chunk_prep_cache.get(width)
        if fn is None:
            @cuda_lhs_jit(mesh_xy, out_shardings=(nat, nat))
            def _prep(V_all, W_all, pref, q0):
                V_c = jax.lax.dynamic_slice_in_dim(V_all, q0, width, axis=0)
                chi_c = jax.lax.dynamic_slice_in_dim(W_all, q0, width, axis=0)
                return _ab_from_slices(V_c, chi_c, pref, width)
            fn = chunk_prep_cache[width] = _prep
        return fn

    @cuda_lhs_jit(mesh_xy, donate_argnums=(0, 1), out_shardings=(nat, nat))
    def _ab_1q_donate(V_c, chi_c, pref):
        V_m = _mask_face(V_c)
        chi_m = _mask_face(pref * chi_c)
        panel_cap = max(1, min(int(tile_bytes), 256 << 20))
        prod = panel_matmul(V_m, chi_m, mesh=mesh_xy, panel_bytes=panel_cap)
        return _identity_minus(prod), V_m

    def _chunk_write(width: int):
        fn = chunk_write_cache.get(width)
        if fn is None:
            @partial(jax.jit, donate_argnums=(0,), out_shardings=nat)
            def _write(W_all, W_c, q0):
                return jax.lax.dynamic_update_slice_in_dim(W_all, W_c, q0, axis=0)
            fn = chunk_write_cache[width] = _write
        return fn

    def _post_dyson_chunk_room(eff_qc: int, *, keep_v: bool = False) -> bool:
        return _post_cusolvermp_lu_chunk_room(
            p, mesh_xy, n_ext, tile_bytes, eff_qc, keep_v=keep_v, room_key=room_key,
        )

    def _solve_dist(V_flat, chi_flat, pref: jax.Array, *,
                    v_slice_fn=None, on_q_solved=None,
                    pass_v_to_callback: bool = False,
                    out_host=None,
                    release_v: bool = False, release_chi: bool = False,
                    write_output: bool = True, async_writer=None,
                    progress_title: str | None = None):
        from common import collectives
        from distrib_la import Plan as _DlaPlan

        nb = int(chi_flat.shape[0])
        v_spilled = (V_flat is not None) and collectives.is_host_spill(V_flat)
        chi_spilled = collectives.is_host_spill(chi_flat)
        if (v_spilled or v_slice_fn is not None or on_q_solved is not None) and not chi_spilled:
            raise ValueError(
                "_solve_dist: host-staged V, v_slice_fn, or on_q_solved requires host-staged chi0 "
                "(Tier 2); enter through solve_w for automatic promotion"
            )
        host_staged = chi_spilled
        if host_staged:
            eff_qc = 1
        elif qc_key is not None:
            eff_qc = min(nb, qc_key)
        elif room_key is not None:
            eff_qc = dyson_q_chunk(n_ext, nb, px * py, allocator_room=room_key)
        else:
            eff_qc = nb
        posted = _post_dyson_chunk_room(eff_qc, keep_v=bool(pass_v_to_callback and chi_spilled))
        out_arr = None
        try:
            if not host_staged and eff_qc >= nb:
                A, B = _prepare_ab(V_flat, chi_flat, pref)
                try:
                    out_arr = (
                        p.batched(A, B, donate=True)
                        if isinstance(p, _DlaPlan)
                        else p.batched(A, B)
                    )
                except BaseException:
                    collectives.release_host_spill(A)
                    collectives.release_host_spill(B)
                    raise
                if out_arr is not A:
                    collectives.release_host_spill(A)
                if out_arr is not B:
                    collectives.release_host_spill(B)
                return out_arr
            _p_accepts_donate = isinstance(p, _DlaPlan)
            if chi_spilled:
                def _dist_solve_1q(V_c, chi_c, pref_c):
                    # When pass_v_to_callback=True, keep V_c intact (donate only chi_c
                    # via _prepare_ab) so on_q_solved reuses V_c without a 2nd disk read.
                    if pass_v_to_callback:
                        A_c, B_c = _prepare_ab(V_c, chi_c, pref_c)
                    else:
                        A_c, B_c = _ab_1q_donate(V_c, chi_c, pref_c)
                    del V_c, chi_c
                    try:
                        W_c = (
                            p.batched(A_c, B_c, donate=True)
                            if _p_accepts_donate else p.batched(A_c, B_c)
                        )
                    except BaseException:
                        collectives.release_host_spill(A_c)
                        collectives.release_host_spill(B_c)
                        raise
                    if W_c is not A_c:
                        collectives.release_host_spill(A_c)
                    if W_c is not B_c:
                        collectives.release_host_spill(B_c)
                    return W_c

                out_arr = _run_1q_host_staged_dyson(
                    V_flat, chi_flat, pref,
                    solve_1q_fn=_dist_solve_1q,
                    mesh_xy=mesh_xy, n_ext=n_ext,
                    v_slice_fn=v_slice_fn,
                    on_q_solved=on_q_solved,
                    pass_v_to_callback=bool(pass_v_to_callback),
                    out_host=out_host,
                    release_v_on_consume=release_v,
                    release_chi_on_consume=release_chi,
                    write_output=write_output,
                    async_writer=async_writer,
                    progress_title=progress_title,
                    donate_v=not bool(pass_v_to_callback),
                    sync_last_when_no_output=bool(posted),
                )
                return out_arr
            # Resident q-chunked distributed Dyson: materialize only eff_qc parents
            # in (A, B) plus C++ 1-q transpose scratch (d_A_col, d_B_col) and update chi_flat in place.
            W_acc = chi_flat
            rep0 = NamedSharding(mesh_xy, P())
            prog = None
            if progress_title and nb >= 1:
                from common.progress import LoopProgress
                prog = LoopProgress(
                    nb, title=progress_title, item_name="q-point",
                    max_updates=min(nb, 10), quiet_single=True,
                )
                prog.start()
            for q0 in range(0, nb, eff_qc):
                w = min(eff_qc, nb - q0)
                q1 = q0 + w
                q0_i = device_put_process_local_cached(np.int32(q0), rep0)
                A_c, B_c = _chunk_prep(w)(V_flat, W_acc, pref, q0_i)
                W_c = (
                    p.batched(A_c, B_c, donate=True)
                    if _p_accepts_donate else p.batched(A_c, B_c)
                )
                del A_c, B_c
                is_last = (q0 + w >= nb)
                if write_output:
                    W_acc = _chunk_write(w)(W_acc, W_c, q0_i)
                elif (posted and is_last
                      and isinstance(W_c, jax.Array)
                      and not isinstance(W_c, jax.core.Tracer)
                      and not W_c.is_deleted()):
                    jax.block_until_ready(W_c)
                if isinstance(W_c, jax.Array) and not W_c.is_deleted():
                    W_c.delete()
                del W_c
                if prog is not None:
                    prog.step(
                        count=w,
                        note=(f"q {q0 + 1}..{q1} / {nb}" if w > 1 else None),
                    )
            if prog is not None:
                prog.finish()
            if not write_output:
                if isinstance(W_acc, jax.Array) and not W_acc.is_deleted():
                    W_acc.delete()
                out_arr = None
                return None
            out_arr = W_acc
            return out_arr
        finally:
            if posted:
                _active_exc = sys.exc_info()[1]
                try:
                    if (isinstance(out_arr, jax.Array)
                            and not isinstance(out_arr, jax.core.Tracer)
                            and not out_arr.is_deleted()):
                        jax.block_until_ready(out_arr)
                except BaseException:
                    if _active_exc is None:
                        raise
                finally:
                    p.chunk_room(n_ext, n_ext, None)

    _w_solve_cache[cache_key] = _solve_dist
    return _solve_dist


def produce_w_bank(wfns, meta, config, *, mesh_xy, sym, sample_plan, bank_io, print_fn=print):
    """Produce physical Wc/dWc_ds in the current-map scratch transaction.

    ``sample_plan`` is the resolved flat point/role plan. ``bank_io`` names the
    initialized scratch, identity, authenticated Coulomb resource and provider
    workspace bounds. Runtime samples have shape
    ``[q_batch,sample_batch,mu_p,mu_p]`` at ``P(None,None,'x','y')``; units are
    Ry and Ry^-1. See ``gw.response_bank`` for the stage machinery.
    """
    from .response_bank import produce_sample_bank
    return produce_sample_bank(wfns, meta, config, mesh_xy=mesh_xy, sym=sym,
                               sample_plan=sample_plan, bank_io=bank_io, print_fn=print_fn)


def compute_response_moments(wfns, meta, config, *, mesh_xy, sym, bank_io):
    """Write exact physical M1/M3 (Ry^3/Ry^5) from six correlations.

    Runtime moments are ``[q_batch,mu_p,mu_p]`` at ``P(None,'x','y')``.
    The physical expansion coefficients are 2M1 and 2M3; no M5 is produced.
    Resources and current-state identity follow :func:`produce_w_bank`.
    """
    from .response_bank import compute_moment_bank
    return compute_moment_bank(wfns, meta, config, mesh_xy=mesh_xy, sym=sym,
                               bank_io=bank_io)


def response_coulomb_powers(
    meta, config, *, mesh_xy, bank_io, q_span,
    need_sqrt: bool = True, need_inv: bool = True,
):
    """Read one authenticated parent batch and return H, H_pinv, receipt.

    H=V^1/2 and H_pinv=V^-1/2 on the numerical PSD support (zero outside).
    Both outputs are packed complex128 ``[b,mu_p,mu_p]`` face arrays at
    ``P(None,'x','y')`` (or ``None`` for a root explicitly disabled via
    ``need_sqrt=False`` / ``need_inv=False`` on staged roots).
    """
    from .response_bank import (_bank_execution, _coulomb_batch, _receipt,
                                authenticate_coulomb)
    authenticate_coulomb(bank_io, bank_io["coulomb"]["q_irr_full_idx"])
    receipt = _receipt("coulomb", {}, bank_io)
    execute = _bank_execution(meta, mesh_xy, receipt, config)
    h, hi, ranks = _coulomb_batch(
        meta, config, bank_io, mesh_xy, q_span, execute,
        need_sqrt=bool(need_sqrt), need_inv=bool(need_inv),
    )
    receipt.update(support_ranks=ranks, completion=True)
    return h, hi, receipt


def _w_solve_pref_scalar(meta) -> float:
    """The physical-state prefactor in front of χ₀ in the Dyson solve; see docs/theory/bispinor-gw.md#dyson."""
    nq = int(meta.nk_tot)
    nspin = max(1, int(getattr(meta, 'nspin', 1)))
    nspinor_wfnfile = max(1, int(meta.nspinor_wfnfile))
    return 2.0 / (
        float(max(1, nq)) ** 0.5
        * float(nspin)
        * float(nspinor_wfnfile))


def dyson_route_prices(n, stack, ranks, contexts, lu_workspace=None, *,
                       q_chunk=None, host_staged_tier: int = 0,
                       keep_v_live: bool = False,
                       donate_cuda: bool = False):
    """``(local, distributed)`` :class:`lxkit.memory.Price` of the W Dyson solve of
    ``stack`` q parents at side ``n`` on ``ranks`` devices (:func:`_dyson_route`'s
    admission, and ``gw.stage_inventory``'s).  ``contexts``: the providers'
    contexts the distributed route opens (``lxkit.memory.contexts()``);
    ``lu_workspace``: its provider's solve workspace outside XLA
    (:func:`dyson_lu_workspace`); ``q_chunk``: the distributed route's q-chunk
    width (default ``stack``, full batch; ``< stack`` from :func:`dyson_q_chunk`);
    ``host_staged_tier``: ``0`` resident (both V and chi0 on GPU), or ``2``
    (any ``> 0``) host-staged 1-q (both V and chi0 on ``QHostSpill``);
    ``keep_v_live``: for ``tier > 0``, ``True`` when 1-q ``V_c`` stays live
    across the LU solve for probe/callback (``5·M + lu_ws`` vs static ``4·M``).

    Local stages in rounds of at most ``P`` parents (1 whole matrix/rank/round =
    ``5·16·n²`` beside the face stacks).  Distributed peaks at the larger of its
    two phases: resident faces (``2·stack`` for tier 0, ``0`` for tier 2) plus
    ``A, B`` for ``q_chunk`` parents and one 1-q transpose scratch pair
    ``d_A_col, d_B_col`` (``2·q_chunk + 2`` tiles, plus ``+1`` when ``keep_v_live``)
    beside the vendor workspace, or the A-build phase (capped at ``256 MiB``
    panel scratch in Tier 2)."""
    from lxkit import memory
    n2 = 16.0 * n * n
    stack = int(stack)
    tier = 2 if int(host_staged_tier) > 0 else 0
    live_stack = 2 * stack if tier == 0 else 0
    local_spread = (3 * stack if tier == 0 else 3) * n2
    local_price = memory.Price(operands=memory.Term(
        spread=local_spread, grid=lambda p: 5 * n2,
        source="V, chi, W faces + 1-round whole parent (3) + one LU pair (2)"), ranks=ranks)
    tile = n2 / int(ranks)
    qc = (1 if tier > 0 else (stack if q_chunk is None else max(1, min(stack, int(q_chunk)))))
    qb = max(1, min(qc, (128 << 20) // max(1, int(tile))))
    ws = lu_workspace or memory.Term()
    extra_v_tile = 1 if (tier > 0 and keep_v_live) else 0
    rm_tiles = 0 if (tier > 0 and donate_cuda) else 2
    lu_tiles = live_stack + 2 * qc + rm_tiles + extra_v_tile
    if tier > 0:
        # Tier 2 1-q Dyson: _ab_1q_donate caps panel_matmul scratch at 256 MiB
        # (<= 2*M) while donating V_c -> B.  With CUDA donated solve_lu (rm_tiles=0),
        # Phase 1 peaks at 3*M + min(2*M, 256 MiB) and Phase 2 (LU) peaks at
        # 2*M + lu_ws (static) or 3*M + lu_ws (keep_v_live); off CUDA donation,
        # Phase 1 peaks at 4*M + min(2*M, 256 MiB) and Phase 2 at 4*M / 5*M + lu_ws.
        panel_cap = min(2.0 * tile, float(256 << 20))
        build_base = 3.0 if donate_cuda else 4.0
        build_over = max(
            0.0,
            (build_base * tile + panel_cap) - lu_tiles * tile - ws.at(int(ranks)),
        )
        build_src = "Tier 2 1-q A-build panel cap (<= 256 MiB) beyond the LU"
    else:
        build_over = max(0.0, (live_stack + qc + 6 * qb) * tile - lu_tiles * tile - ws.at(int(ranks)))
        build_src = f"A-build q block ({qb} q, 6 tiles a q) beyond the LU"
    mesh_price = memory.Price(operands=memory.Term(
        spread=lu_tiles * n2,
        source=(f"V, chi faces (tier {tier}) + A, B for q_chunk={qc}/{stack} "
                f"+ 1-q transpose scratch ({lu_tiles} tiles)")),
        xla=memory.Term(build_over, source=build_src),
        vendor=ws, outside=contexts, ranks=ranks)
    return local_price, mesh_price


def dyson_lu_workspace(n, px, py, platform="CUDA", room=None):
    """The distributed W Dyson's solve workspace outside XLA per rank (:class:`lxkit.memory.Term`)
    on a ``px x py`` mesh: cuSOLVERMp's on CUDA, ``distrib_la.workspace.lu_workspace_model``
    at the layout its solve plan runs in ``room`` (:func:`dyson_room`; the shapes against the
    leg's measured rows; the source names the row); ROCm ``native2d`` panel buffers on ROCm;
    nothing for CPU/other providers.  Raises ``lu_layout``'s ValueError where cuSOLVERMp
    refuses the mesh (non-square, one tile over the room)."""
    from lxkit import memory
    plat_u = str(platform or "CUDA").strip().upper()
    if plat_u == "ROCM":
        n_i = max(0, int(n))
        px_i, py_i = max(1, int(px)), max(1, int(py))
        if px_i * py_i <= 1 or n_i <= 0:
            return memory.Term(source="ROCM single-rank solve_lu: no distributed panel workspace")
        panel_w = min(128, n_i)
        # native2d panel copies across row/col communicators: 16 * w * n * (2/px + 2/py) per rank.
        spread = 16.0 * float(panel_w) * float(n_i) * float(2 * py_i + 2 * px_i)
        return memory.Term(
            spread=spread,
            source="ROCM native2d solve_lu panel workspace",
        )
    if plat_u != "CUDA":
        return memory.Term(source=f"{plat_u} solve_lu: workspace inside the program")
    from ffi import _services
    _services.ensure_on_path()
    from distrib_la import lu_workspace_model
    return lu_workspace_model(int(n), int(px), int(py), 16, room)


def dyson_contexts(platform="CUDA"):
    """The provider contexts the distributed W Dyson prices outside the pool: on CUDA both
    cuSOLVERMp grids a GW process holds (``distrib_la.provider_contexts``), else the leg's."""
    from lxkit import memory
    plat_u = str(platform or "CUDA").strip().upper()
    return memory.contexts(layouts=2 if plat_u == "CUDA" else 1)


def dyson_room(n, stack, ranks, budget, contexts=0.0, allocator_room=None, *,
               q_chunk=None, host_staged_tier: int = 0):
    """The distributed W Dyson plan's room per rank beside what its solve holds and its provider
    contexts (``contexts`` bytes), capped by the allocator's current room: what its solve plan
    gets as ``budget_bytes`` (the size route's cap, and the room cuSOLVERMp's one tile per rank
    must fit, ``distrib_la._cusolvermp.lu_one_tile``), so the admission prices the layout it runs.
    The solve holds live faces (``2·stack`` for tier 0, ``0`` for tier 2) and ``(A, B)``
    for ``q_chunk`` parents plus one 1-q transpose pair (:func:`dyson_route_prices`);
    ``lu_one_tile`` prices that 1-q transposed pair itself, so the room leaves out
    ``live_stack + 2·q_chunk`` faces."""
    tier = 2 if int(host_staged_tier) > 0 else 0
    qc = (1 if tier > 0 else
          (dyson_q_chunk(n, stack, ranks, budget, contexts=contexts, allocator_room=allocator_room)
           if q_chunk is None else max(1, min(int(stack), int(q_chunk)))))
    live_stack = 2 * int(stack) if tier == 0 else 0
    faces = 16.0 * n * n * (live_stack + 2 * qc) / int(ranks)
    room = max(0, int(budget - faces - float(contexts)))
    if allocator_room is None:
        return room
    # allocator_room is measured while live faces are already on device, before (A, B)
    # for qc parents are allocated (lu_one_tile prices the 1-q transpose pair itself).
    work_faces = 16.0 * n * n * (2 * qc) / int(ranks)
    return min(room, max(0, int(allocator_room - work_faces)))


def _dyson_route_plan(dyson, n, stack, mesh_xy, *, host_staged_tier: int = 0,
                      keep_v_live: bool = False):
    """``("local" | "distributed", room, q_chunk)``: shared planner for :func:`_dyson_route`
    and :func:`_resolve_w_solve_fn` so admission and execution always use the same
    ``dyson_budget``, ``contexts``, ``memory.room()`` snapshot, and ``q_chunk``."""
    from common.gpu_utils import device_budget_bytes
    from distrib_la import mesh_platform
    from lxkit import memory
    ranks = int(mesh_xy.size)
    tier = 2 if int(host_staged_tier) > 0 else 0
    site = f"W Dyson {int(stack)} x {int(n)}^2" + (f" (host-staged T{tier})" if tier > 0 else "")
    budget = device_budget_bytes()
    if ranks <= 1:
        return ("distributed", None, None) if dyson == "distributed" else ("local", None, None)
    platform = str(mesh_platform(mesh_xy) or "CUDA").strip().upper()
    contexts = dyson_contexts(platform)
    # memory.resolve(..., linalg="distributed") holds second_context outside room(),
    # not inside budget; account for it against budget when contexts(layouts=2) withheld 0.
    sec_ctx = float(memory.run().get("second_context", 0.0)) if (
        platform == "CUDA" and contexts.fixed == 0.0) else 0.0
    dyson_budget = max(0.0, budget - sec_ctx)
    alloc_room = memory.room()
    qc = (1 if tier > 0 else
          dyson_q_chunk(n, stack, ranks, dyson_budget, contexts=contexts.fixed,
                        allocator_room=alloc_room))
    room = dyson_room(n, stack, ranks, dyson_budget, contexts.fixed, alloc_room,
                      q_chunk=qc, host_staged_tier=tier)
    try:
        lu_ws, refused = dyson_lu_workspace(n, mesh_xy.shape['x'], mesh_xy.shape['y'],
                                            platform, room), None
    except ValueError as exc:
        lu_ws, refused = None, exc
    if dyson == "distributed":
        if refused is not None:
            raise refused
        return "distributed", room, qc
    local_price, mesh_price = dyson_route_prices(
        n, stack, ranks, contexts, lu_ws, q_chunk=qc, host_staged_tier=tier,
        keep_v_live=bool(keep_v_live), donate_cuda=(platform == "CUDA"))

    def probe():
        from ffi import _services
        _services.ensure_on_path()
        from distrib_la import resolve_backend
        resolve_backend("solve_lu", "distributed", mesh_xy, n=int(n), room=room)
    routes = (("local", local_price),) + (() if refused else (("distributed", mesh_price),))
    route = memory.admit(site, routes, budget, probe=probe)
    if route == "local" and local_price.bytes() > budget:
        raise RuntimeError(f"GATE w_dyson_capacity: {site} has no admitted route; "
                           + (f"the distributed solve is refused ({refused}); " if refused else "")
                           + f"whole-parent algebra needs {int(local_price.bytes())} bytes/rank "
                           f"over budget {int(budget)} and its distributed fallback did not fit")
    return ("local", None, None) if route == "local" else ("distributed", room, qc)


def _dyson_route(dyson, n, stack, mesh_xy):
    """Compat 2-tuple view of :func:`_dyson_route_plan` for unit tests."""
    return _dyson_route_plan(dyson, n, stack, mesh_xy)[:2]


def _resolve_w_solve_fn(meta, mesh_xy, *, n_rmu, n_rmu_logical=None,
                        dyson_solver=None,
                        distrib_la_batched_route: str = "batch_reshard",
                        pref=None, nq=None, stack=None,
                        host_staged_tier: int = 0,
                        keep_v_live: bool = False):
    """Return ``(solve_fn, pref)`` for the requested W plan; see docs/theory/bispinor-gw.md#dyson.

    ``pref``/``nq`` given (a caller with no ISDF ``meta``, e.g. the plane-wave
    response sphere): χ₀'s prefactor and the q count come from the caller.
    ``stack`` is the operands' q extent, which prices the local plan
    (:func:`_dyson_route`)."""
    from .gw_config import normalize_w_dyson_solver
    nq = int(meta.nk_tot) if nq is None else int(nq)
    stack_n = nq if stack is None else int(stack)
    dyson = normalize_w_dyson_solver(dyson_solver)
    routed, room, routed_qc = _dyson_route_plan(
        dyson, int(n_rmu), stack_n, mesh_xy, host_staged_tier=int(host_staged_tier),
        keep_v_live=bool(keep_v_live))
    if routed != dyson:
        # The provider plan, not route (c): staged whole matrices are what did not fit.
        dyson, distrib_la_batched_route = routed, "auto"
    pref_scalar = _w_solve_pref_scalar(meta) if pref is None else complex(pref)

    # Scalar charge solves take their logical prefix from ``meta``.  The
    # packed photon solve is a direct sum of independently padded channel
    # blocks and therefore has no single charge-logical prefix; its caller
    # passes the complete packed carrier extent explicitly.  Never infer the
    # latter from ``n_rmu`` merely because it is the array width -- that was
    # the historical opt-out-by-omission path for scalar padding.
    n_log = (int(getattr(meta, 'mu_solve_extent', meta.n_rmu))
             if n_rmu_logical is None else int(n_rmu_logical))

    q_chunk = routed_qc if (dyson == "distributed" and stack_n > 1) else None

    solve_fn = _get_w_solve_fn(
        mesh_xy, nq, n_rmu, n_log, mode=dyson,
        distrib_la_batched_route=distrib_la_batched_route, room=room, q_chunk=q_chunk)
    return solve_fn, device_put_process_local_cached(
        np.asarray(pref_scalar, dtype=np.complex128), NamedSharding(mesh_xy, P()))


def _require_w_operand_geometry(V_q, chi0_q, meta, mesh_xy, *,
                                n_rmu_logical=None, axis=None):
    """Authenticate the public Dyson carrier without owning its q set; see docs/theory/bispinor-gw.md#dyson.

    ``axis`` (a ``runtime.padding.PaddedAxis``) is the carrier of a caller with
    no ISDF ``meta``; its logical prefix is the solve extent."""
    v_shape = tuple(int(n) for n in V_q.shape)
    chi_shape = tuple(int(n) for n in chi0_q.shape)
    if v_shape != chi_shape:
        raise ValueError(
            "solve_w requires V_q and chi0_q to have the same padded "
            f"(q,mu,nu) extent; got V_q.shape={v_shape} and "
            f"chi0_q.shape={chi_shape}.")
    if len(v_shape) != 3 or v_shape[0] < 1 or v_shape[1] != v_shape[2]:
        raise ValueError(
            "solve_w requires equal rank-3 square (q,mu,nu) operands; "
            f"got V_q.shape=chi0_q.shape={v_shape}.")
    if axis is None and meta is None:
        raise ValueError("solve_w: meta=None needs axis= (the carrier PaddedAxis)")
    if axis is not None:
        if meta is not None or n_rmu_logical is not None:
            raise ValueError("solve_w: axis= replaces meta's carrier and n_rmu_logical; "
                             "pass meta=None and no n_rmu_logical with it")
        n_logical, mu_axis = int(axis.logical), axis
    else:
        n_logical = (int(getattr(meta, 'mu_solve_extent', meta.n_rmu))
                     if n_rmu_logical is None else int(n_rmu_logical))
        basis = getattr(meta, "mu_basis", None)
        mu_axis = (basis.solve_axis if basis is not None and n_rmu_logical is None
                   else padded_mu_axis(n_logical, mesh_xy))
    authenticate_padded_axis(
        mu_axis.logical, v_shape[1], mu_axis,
        name="Dyson row-centroid carrier")
    authenticate_padded_axis(
        mu_axis.logical, v_shape[2], mu_axis,
        name="Dyson column-centroid carrier")
    return n_logical


def solve_w(V_q, chi0_q, meta, mesh_xy, *, dyson_solver=None,
            n_rmu_logical=None,
            distrib_la_batched_route: str = "batch_reshard",
            pref=None, axis=None,
            v_slice_fn=None,
            on_q_solved=None,
            pass_v_to_callback: bool = False,
            out_host=None,
            release_v: bool = False,
            release_chi: bool = False, write_output: bool = True,
            host_staged_tier: int | None = None,
            async_writer=None,
            progress_title: str | None = None):
    """W(q) = (I − pref·V χ₀)⁻¹ V via a Dyson solve; see docs/theory/bispinor-gw.md#dyson.

    ISDF callers pass ``meta`` (the prefactor 2/(√N_k·n_spin·n_spinor) and the
    centroid carrier).  A caller with no ISDF ``meta`` (the plane-wave response
    sphere, ``gw.plane_wave_screening``) passes ``meta=None``, ``pref`` and
    ``axis`` (the carrier ``PaddedAxis``) instead.

    ``V_q`` and ``chi0_q`` may be :class:`common.collectives.HostSpill` /
    :class:`common.collectives.QHostSpill`, or ``V_q=None`` with a per-``q``
    ``v_slice_fn(q)`` provider, in which case the solve runs strictly 1-q at a
    time (Tier 2) with optional per-q ``on_q_solved(q, W_c)`` callback.  Mixed
    ``(V_host, device chi0)`` callers are promoted to Tier 2 automatically and
    restored to device when ``out_host is None``."""
    from common import collectives

    if (V_q is None) == (v_slice_fn is None):
        raise ValueError("solve_w requires exactly one of V_q or v_slice_fn")
    n_logical = _require_w_operand_geometry(
        chi0_q if V_q is None else V_q, chi0_q, meta, mesh_xy,
        n_rmu_logical=n_rmu_logical, axis=axis)
    if meta is None and pref is None:
        raise ValueError("solve_w: meta=None needs pref= (χ₀'s prefactor)")
    v_spilled = (V_q is not None) and collectives.is_host_spill(V_q)
    chi_spilled = collectives.is_host_spill(chi0_q)
    auto_promoted = False
    if (v_spilled or v_slice_fn is not None or on_q_solved is not None) and not chi_spilled:
        chi0_q = collectives.ensure_q_host_spill(chi0_q, consume=True)
        chi_spilled = True
        release_chi = True
        auto_promoted = True
    tier = 2 if (chi_spilled or (host_staged_tier is not None and int(host_staged_tier) > 0)) else 0
    nq_arg = int(chi0_q.shape[0])
    solve_fn, pref = _resolve_w_solve_fn(
        meta, mesh_xy, n_rmu=chi0_q.shape[1],
        n_rmu_logical=n_logical, dyson_solver=dyson_solver,
        distrib_la_batched_route=distrib_la_batched_route,
        pref=pref, nq=None if meta is not None else nq_arg,
        stack=nq_arg, host_staged_tier=tier,
        keep_v_live=bool(pass_v_to_callback))
    with jax_profile.annotation("W_solve"):
        if not chi_spilled:
            if progress_title is not None and not hasattr(solve_fn, "lower"):
                return solve_fn(V_q, chi0_q, pref, progress_title=progress_title)
            return solve_fn(V_q, chi0_q, pref)
        # Local solve_fn is a @jax.jit (has .lower); distributed solve_fn is _solve_dist.
        if hasattr(solve_fn, "lower"):
            solve_1q = _get_w_solve_fn(
                mesh_xy, 1, int(chi0_q.shape[1]), int(n_logical), mode="local")
            res = _run_1q_host_staged_dyson(
                V_q, chi0_q, pref,
                solve_1q_fn=solve_1q,
                mesh_xy=mesh_xy, n_ext=int(chi0_q.shape[1]),
                v_slice_fn=v_slice_fn,
                on_q_solved=on_q_solved,
                pass_v_to_callback=bool(pass_v_to_callback),
                out_host=out_host,
                release_v_on_consume=release_v,
                release_chi_on_consume=release_chi,
                write_output=write_output,
                async_writer=async_writer, progress_title=progress_title,
                donate_v=False, sync_last_when_no_output=False)
        else:
            res = solve_fn(
                V_q, chi0_q, pref,
                v_slice_fn=v_slice_fn,
                on_q_solved=on_q_solved,
                pass_v_to_callback=bool(pass_v_to_callback),
                out_host=out_host,
                release_v=release_v,
                release_chi=release_chi, write_output=write_output,
                async_writer=async_writer, progress_title=progress_title)
    if auto_promoted and write_output and out_host is None and res is not None:
        return collectives.restore_any_host_spill(res, consume=True)
    return res


def _chi_parent_face_kwargs(wfns) -> dict:
    """Return Green-function shape and typed raw-parent transport arguments."""
    from .wavefunction_bundle import green_face_kernel_kwargs
    return green_face_kernel_kwargs(wfns)


def _place_on_carrier(arr, carrier_ref, *, cached: bool = True):
    """Place a small host control array replicated on ``carrier_ref``'s mesh (0 XLA compiles)."""
    sh = getattr(carrier_ref, "sharding", None)
    if isinstance(sh, NamedSharding):
        rep = NamedSharding(sh.mesh, P())
        return (device_put_process_local_cached(arr, rep) if cached
                else device_put_process_local(arr, rep))
    return jnp.asarray(arr)


def _chi_layout_operands(wfns, eref):
    """Select face operands and physical valence/conduction masks for the minimax response."""
    s = wfns.slices
    carrier = wfns.green_parent
    if carrier is None:
        carrier = wfns
    mask_v = carrier.band_mask(s.val)
    mask_c = carrier.band_mask(s.cond)
    eref_f = float(eref)
    if eref_f == 0.0:
        enk_full = carrier.enk
    else:
        enk_h = np.asarray(jax.device_get(carrier.enk), dtype=np.dtype(carrier.enk.dtype)) - eref_f
        enk_full = _place_on_carrier(enk_h, carrier.enk, cached=False)
    psi_mun_op = carrier.psi_nmu if carrier.psi_mun is None else carrier.psi_mun
    return (psi_mun_op, carrier.psi_nmu,
            mask_v, mask_c, enk_full)


# ----------------------------------------------------------------------------
# Gapped imaginary-time response (step occupations): host prep and wrappers.
# Every public entry below builds its nodes through ``_minimax_chi_operands``
# and runs the one kernel through ``_run_minimax_chi``.
# ----------------------------------------------------------------------------

def _gap_edges(wfns, energy_reference):
    """Return ``(eref, vmax, cmin)``: the step partition's valence maximum and conduction minimum about ``energy_reference``, host floats in Ry.

    This zero-temperature imaginary-time producer is bounded only for a
    positive gap: every node factor ``e^{-(e_c - e_v) tau}`` and the prefold
    ``e^{-tau E_gap}`` decay when ``cmin > vmax`` and grow without bound for
    an overlapping valence/conduction pair.  The gap is checked here, on the
    replicated energy table every rank reads, so the refusal is collective.
    """
    s = wfns.slices
    eref = 0.0 if energy_reference is None else float(energy_reference)
    enk_v_host = np.asarray(jax.device_get(wfns.enk[:, s.val]), dtype=np.float64) - eref
    enk_c_host = np.asarray(jax.device_get(wfns.enk[:, s.cond]), dtype=np.float64) - eref
    vmax, cmin = float(np.max(enk_v_host)), float(np.min(enk_c_host))
    if not cmin > vmax:
        raise ValueError(
            "GATE chi0_laplace_needs_gap: the zero-temperature imaginary-time "
            "chi0 received overlapping valence and conduction energies.\n"
            f"  got:  cmin - vmax = {cmin - vmax!r} Ry over slices.val / "
            "slices.cond\n"
            "  want: cmin - vmax > 0\n"
            "  why:  the node factors e^{-(e_c - e_v) tau} of an overlapping "
            "pair grow with tau; the sum diverges instead of converging\n"
            "  fix:  a gapless system takes the fractional-occupation routes "
            "(compute_mode = mpa on a WFN whose occupations make it a metal)\n"
            "  doc:  docs/theory/bispinor-gw.md#dyson")
    return eref, vmax, cmin


def _minimax_chi_operands(wfns, eref, vmax, cmin, t, alpha):
    """Pack complex128 nodes with the face operands and the two edge references."""
    ref = wfns.enk
    nodes = MinimaxNodes(
        t=_place_on_carrier(np.asarray(t, dtype=np.complex128), ref),
        alpha=_place_on_carrier(np.asarray(alpha, dtype=np.complex128), ref),
    )
    return (
        nodes, *_chi_layout_operands(wfns, eref),
        _place_on_carrier(np.asarray(vmax, dtype=np.float64), ref),
        _place_on_carrier(np.asarray(cmin, dtype=np.float64), ref),
    )


# One-shot metadata handoff from precompile_chi0 -> compute_chi0 (zero device arrays)
# so compile-time table allocations never cause compute_chi0 to re-plan a different 2D grid.
# Keyed by weakref.ref(k_unfold_plan) with weakref.finalize eviction (never raw id()).
_CHI_PRECOMPILED_SUBTILE_ROOM: dict = {}


def clear_chi_precompile_cache() -> None:
    """Clear the precompile_chi0 -> compute_chi0 2D sub-tile room handoff cache."""
    _CHI_PRECOMPILED_SUBTILE_ROOM.clear()


try:
    import runtime as _runtime_hooks
    if hasattr(_runtime_hooks, "register_stage_cache_hook"):
        _runtime_hooks.register_stage_cache_hook(
            "gw.w_isdf.clear_chi_precompile_cache", clear_chi_precompile_cache,
        )
except (ImportError, AttributeError, RuntimeError) as _hook_exc:
    log.debug("register_stage_cache_hook skipped for clear_chi_precompile_cache: %s", _hook_exc)


def _run_minimax_chi(wfns, meta, mesh_xy, args, *, n_out=1,
                     complex_contour=False, compile_only=False,
                     selected_q=None, q_neg_idx=None,
                     return_host_spill: bool = False,
                     out_spill=None,
                     _force_chi_subtile_2d: tuple[int, int] | None = None):
    """Execute, or only lower and compile, the gapped response kernel on ``args``.

    The kernel is sized from the carrier ``_chi_layout_operands`` hands it:
    the raw parents with their unfold plan when present, else the full-k faces.
    When 1x1 resident ``"axis"`` does not fit HBM, automatically cascades to 2D
    ``(μ_b, ν_c)`` sub-tile ``"axis"`` (streaming directly into a ``QHostSpill``
    in ``<= 512 MiB`` strips when ``return_host_spill=True``), falling back to
    ``"face"`` only if orbit cuts cannot fit.
    """
    ensure_jax_compile_cache()
    from .subtile_stream import is_psi_nmu_sharding
    left_is_nmu = (args[1] is args[2]) or is_psi_nmu_sharding(args[1])
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    nk = int(kgrid[0] * kgrid[1] * kgrid[2])
    real_times = not np.any(np.imag(np.asarray(jax.device_get(args[0].t))))
    pkwargs = _chi_parent_face_kwargs(wfns)
    k_unfold_plan = pkwargs.get("k_unfold_plan")
    face_shape = pkwargs.get("face_shape")
    right_face_shape = pkwargs.get("right_face_shape")
    can_subtile_fused = (
        face_shape is not None
        and right_face_shape is None
        and k_unfold_plan is not None
        and not isinstance(k_unfold_plan, tuple)
    )
    chi_plan = None
    if can_subtile_fused:
        from distrib_la import mesh_platform as _mesh_platform

        n_q_out = nk if selected_q is None else len(tuple(selected_q))
        if _force_chi_subtile_2d is not None:
            chi_plan = choose_chi_subtile_2d(
                mesh_xy=mesh_xy, kgrid=kgrid, k_unfold_plan=k_unfold_plan,
                face_shape=face_shape, n_out=int(n_out), n_q_out=int(n_q_out),
                complex_contour=bool(complex_contour), real_times=bool(real_times),
                out_host_spill=bool(return_host_spill),
                _force_chi_subtile_2d=_force_chi_subtile_2d,
            )
        elif str(_mesh_platform(mesh_xy)).upper() != "CPU":
            from common.gpu_utils import device_budget_bytes
            from lxkit import memory as _mem

            nk_in_p, nb_full_p, n_rmu_p, ns_p = (int(v) for v in face_shape)
            ranks_p = max(1, int(mesh_xy.size))
            f_est = (
                (1.0 if left_is_nmu else 2.0)
                * 16.0 * float(nk_in_p) * float(nb_full_p) * float(ns_p) * float(n_rmu_p)
                / float(ranks_p)
            )
            b_cur = float(device_budget_bytes())
            live_cur = float(_mem.room(bucketed=False)) if _mem.run() else None
            room_cur = max(0.0, min(b_cur - f_est, live_cur) if live_cur is not None else (b_cur - f_est))
            try:
                plan_ref = weakref.ref(k_unfold_plan)
            except TypeError:
                plan_ref = None
            pre_key = (
                (
                    _mesh_key(mesh_xy), kgrid, int(n_out), int(n_q_out),
                    bool(complex_contour), bool(real_times), bool(return_host_spill),
                    tuple(int(v) for v in face_shape), plan_ref,
                )
                if plan_ref is not None else None
            )
            if compile_only:
                chi_plan = choose_chi_subtile_2d(
                    mesh_xy=mesh_xy, kgrid=kgrid, k_unfold_plan=k_unfold_plan,
                    face_shape=face_shape, n_out=int(n_out), n_q_out=int(n_q_out),
                    complex_contour=bool(complex_contour), real_times=bool(real_times),
                    out_host_spill=bool(return_host_spill),
                    budget_bytes=b_cur, F_bytes=f_est, live_room_bytes=room_cur,
                )
                if pre_key is not None:
                    _CHI_PRECOMPILED_SUBTILE_ROOM[pre_key] = (b_cur, room_cur, chi_plan)
                    weakref.finalize(
                        k_unfold_plan, _CHI_PRECOMPILED_SUBTILE_ROOM.pop, pre_key, None,
                    )
            else:
                pre_hit = (
                    _CHI_PRECOMPILED_SUBTILE_ROOM.pop(pre_key, None)
                    if (pre_key is not None and plan_ref is not None and plan_ref() is k_unfold_plan)
                    else None
                )
                if (
                    pre_hit is not None
                    and abs(pre_hit[0] - b_cur) <= 1.0
                    and (pre_hit[1] <= 0.0 or room_cur >= 0.85 * pre_hit[1])
                ):
                    chi_plan = pre_hit[2]
                else:
                    chi_plan = choose_chi_subtile_2d(
                        mesh_xy=mesh_xy, kgrid=kgrid, k_unfold_plan=k_unfold_plan,
                        face_shape=face_shape, n_out=int(n_out), n_q_out=int(n_q_out),
                        complex_contour=bool(complex_contour), real_times=bool(real_times),
                        out_host_spill=bool(return_host_spill),
                        budget_bytes=b_cur, F_bytes=f_est, live_room_bytes=room_cur,
                    )
    if chi_plan is not None:
        from common.collectives import (
            allocate_q_host_spill,
            is_disk_spill,
            release_host_spill,
            write_q_host_subtile,
        )
        from .production_report import log_stage_row
        from .subtile_stream import run_chi_subtile_2d_axis

        n_q_out = nk if selected_q is None else len(tuple(selected_q))
        if not compile_only:
            _spill_tag = ", host-spill" if return_host_spill else ""
            log_stage_row(
                "layout",
                f"axis ({chi_plan.n_row_slabs}x{chi_plan.n_col_slabs} sub-tiles, "
                f"S={chi_plan.S_rows}x{chi_plan.S_cols}, R={chi_plan.R}{_spill_tag})",
            )
        nk_in, nb_full, n_rmu, ns = (int(v) for v in face_shape)
        _in_layout = getattr(wfns, "layout", "face")
        sub_kern = _get_chi_minimax_kernel_subtile_2d(
            mesh_xy, kgrid, nk, int(n_out), bool(complex_contour), face_shape,
            k_unfold_plan=k_unfold_plan, plan_2d=chi_plan,
            real_times=bool(real_times), selected_q=selected_q, q_neg_idx=q_neg_idx)
        psi_mun, psi_nmu = args[1], args[2]
        if compile_only:
            run_chi_subtile_2d_axis(
                psi_mun, psi_nmu, chi_plan,
                mesh_xy=mesh_xy, ns=ns,
                on_tile_fn=None,
                input_layout=_in_layout,
                compile_only=True,
                on_compile_only_fn=lambda out_r_abs, out_c_abs, rw0, cspec0: (
                    sub_kern.lower(args[0], out_r_abs, out_c_abs, *args[3:], rw0, cspec0).compile()
                ),
            )
            return None

        nat = NamedSharding(mesh_xy, P(None, "x", "y"))
        hosts: list = []
        owned_hosts: list = []
        accs: list = []
        upd_res = None
        try:
            if return_host_spill:
                if out_spill is not None:
                    if int(n_out) == 1:
                        hosts.append(out_spill)
                    elif isinstance(out_spill, (tuple, list)) and len(out_spill) == int(n_out):
                        hosts.extend(out_spill)
                    else:
                        raise ValueError(
                            f"_run_minimax_chi: out_spill must be a sequence of length "
                            f"n_out={int(n_out)}, got {type(out_spill).__name__}"
                        )
                else:
                    for _ in range(int(n_out)):
                        h_new = allocate_q_host_spill(
                            (n_q_out, n_rmu, n_rmu), np.complex128, nat, preallocate=True,
                        )
                        hosts.append(h_new)
                        owned_hosts.append(h_new)
            else:
                _z_fn = _get_chi_resident_zeros_fn(mesh_xy, n_q_out, n_rmu)
                for _ in range(int(n_out)):
                    accs.append(_z_fn())
                upd_res = _get_chi_subtile_resident_updater(
                    mesh_xy, chi_plan.S_rows, chi_plan.S_cols,
                )

            def _on_minimax_tile(
                _c_idx, _b_idx, psi_left_b, psi_right_c, rw_d, cspec_d,
                *, rs, rlo, rhi, cs, clo, chi_c, rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d,
            ):
                sub_out = None
                try:
                    sub_out = sub_kern(args[0], psi_left_b, psi_right_c, *args[3:], rw_d, cspec_d)
                    sub_planes = (sub_out,) if int(n_out) == 1 else sub_out
                    if return_host_spill:
                        for o in range(int(n_out)):
                            write_q_host_subtile(
                                hosts[o], sub_planes[o], rs, rlo, rhi, cs, clo, chi_c, delete=True,
                            )
                    else:
                        for o in range(int(n_out)):
                            accs[o] = upd_res(
                                accs[o], sub_planes[o], rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d,
                            )
                        jax.block_until_ready(accs)
                finally:
                    for leaf in jax.tree.leaves(sub_out):
                        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
                            leaf.delete()

            run_chi_subtile_2d_axis(
                psi_mun, psi_nmu, chi_plan,
                mesh_xy=mesh_xy, ns=ns,
                on_tile_fn=_on_minimax_tile,
                input_layout=_in_layout,
            )
        except BaseException:
            for h in owned_hosts:
                release_host_spill(h)
            hosts.clear()
            owned_hosts.clear()
            for a in accs:
                if isinstance(a, jax.Array) and not a.is_deleted():
                    a.delete()
            accs.clear()
            raise
        if return_host_spill:
            for h in hosts:
                if is_disk_spill(h):
                    h.flush(agree=True)
            return hosts[0] if int(n_out) == 1 else tuple(hosts)
        return accs[0] if int(n_out) == 1 else tuple(accs)

    def _finalize_chi_spill(res):
        if not return_host_spill:
            return res
        from common.collectives import (
            is_disk_spill,
            release_host_spill,
            spill_to_q_host,
            write_q_host_slice,
        )
        if int(n_out) == 1:
            if out_spill is not None:
                if (is_disk_spill(out_spill)
                        and tuple(int(s) for s in out_spill.shape) != tuple(int(s) for s in res.shape)):
                    out_spill.reset_for_reuse(
                        tuple(int(s) for s in res.shape), np.dtype(res.dtype), res.sharding,
                    )
                write_q_host_slice(out_spill, 0, res, delete=True)
                if is_disk_spill(out_spill):
                    out_spill.flush(agree=True)
                return out_spill
            return spill_to_q_host(res, delete=True)
        if out_spill is not None:
            if not isinstance(out_spill, (tuple, list)) or len(out_spill) != int(n_out):
                raise ValueError(
                    f"_run_minimax_chi: out_spill must be a sequence of length "
                    f"n_out={int(n_out)}, got {type(out_spill).__name__}"
                )
            for plane, sp in zip(res, out_spill):
                if (is_disk_spill(sp)
                        and tuple(int(s) for s in sp.shape) != tuple(int(s) for s in plane.shape)):
                    sp.reset_for_reuse(
                        tuple(int(s) for s in plane.shape), np.dtype(plane.dtype), plane.sharding,
                    )
                write_q_host_slice(sp, 0, plane, delete=True)
                if is_disk_spill(sp):
                    sp.flush(agree=True)
            return tuple(out_spill)
        spilled: list = []
        try:
            for plane in res:
                spilled.append(spill_to_q_host(plane, delete=True))
            return tuple(spilled)
        except BaseException:
            for sp in spilled:
                release_host_spill(sp)
            for plane in res:
                release_host_spill(plane)
            raise

    kernel = _get_chi_minimax_kernel(
        mesh_xy, kgrid, n_out=n_out, complex_contour=complex_contour,
        real_times=real_times, selected_q=selected_q, q_neg_idx=q_neg_idx,
        left_is_nmu=left_is_nmu, **pkwargs)
    if hasattr(kernel, "row_plan"):

        from .subtile_stream import prepare_green_operands

        selected_R_box: list[int] = [int(getattr(kernel, "R", kernel.row_plan.rows))]

        def build(sum_layout, prepared):
            selected = _get_chi_minimax_kernel(
                mesh_xy, kgrid, n_out=n_out, complex_contour=complex_contour,
                real_times=real_times, sum_layout=sum_layout,
                selected_q=selected_q, q_neg_idx=q_neg_idx,
                left_is_nmu=(left_is_nmu and sum_layout == "face"),
                **pkwargs)
            selected_R_box[0] = int(getattr(selected, "R", selected.row_plan.rows))
            executable = selected.lower(args[0], *prepared, *args[3:]).compile()
            return executable, [executable], selected.native_scratch

        sum_layout, prepared, executable = prepare_green_operands(
            args[1:3], mesh_xy, build, label="Minimax response", compile_only=compile_only)
        if compile_only:
            return None

        from .production_report import log_stage_row
        if sum_layout == "axis":
            log_stage_row("layout", f"axis (R={selected_R_box[0]})")
        else:
            _nk_in, _nb_f, _n_rmu, _ns = (int(v) for v in face_shape)
            _n_pan = _chi_face_panel_count(
                nk_in=_nk_in, nb_full=_nb_f, n_rmu=_n_rmu, ns=_ns,
                R=selected_R_box[0], mesh_xy=mesh_xy)
            log_stage_row("layout", f"face (SUMMA, R={selected_R_box[0]}, {_n_pan} panels)")

        def _release_axis_prepared():
            borrowed = {id(a) for a in args[1:3]}
            for arr in jax.tree.leaves(prepared):
                if isinstance(arr, jax.Array) and id(arr) not in borrowed and not arr.is_deleted():
                    arr.delete()

        try:
            out = executable(args[0], *prepared, *args[3:])
        except BaseException:
            if sum_layout == "axis":
                try:
                    live_prepared = [
                        a for a in jax.tree.leaves(prepared)
                        if isinstance(a, jax.Array) and not a.is_deleted()
                    ]
                    if live_prepared:
                        jax.block_until_ready(live_prepared)
                except BaseException as _sync_exc:
                    log.debug("error unwind: block_until_ready(prepared) failed: %s", _sync_exc)
                _release_axis_prepared()
            raise
        if sum_layout == "axis":
            # Explicitly release freshly-placed axis banks before Dyson begins
            # so they never overlap asynchronously with W.compile / W.exec.
            jax.block_until_ready(out)
            _release_axis_prepared()
        return _finalize_chi_spill(out)
    if compile_only:
        kernel.lower(*args).compile()
        return None
    out = kernel(*args)
    return _finalize_chi_spill(out)


def _laplace_chi_args(wfns, quad, energy_reference):
    """Real-node operands with the one-orientation prefold in the weights; see docs/theory/bispinor-gw.md#dyson."""
    eref, vmax, cmin = _gap_edges(wfns, energy_reference)
    E_gap = cmin - vmax
    tau = np.asarray(quad.tau, dtype=np.float64)
    # Fold the one-orientation prefactor (-exp(-τ·E_gap)) into α.  The
    # kernel adds A_R + conj(A_R), the two ordered particle-hole
    # orientations, before this weight is applied.
    alpha_chi = -1.0 * np.asarray(quad.alpha, dtype=np.float64) * np.exp(-tau * E_gap)
    return _minimax_chi_operands(wfns, eref, vmax, cmin, tau, alpha_chi)


def compute_chi0(wfns, quad, meta, mesh_xy, *, energy_reference=0.0, selected_q=None,
                 return_host_spill: bool = False,
                 out_spill=None,
                 _force_chi_subtile_2d: tuple[int, int] | None = None):
    """Compute χ₀(q) from a wavefunction bundle and minimax quadrature; see docs/theory/bispinor-gw.md#dyson."""
    return _run_minimax_chi(
        wfns, meta, mesh_xy, _laplace_chi_args(wfns, quad, energy_reference),
        selected_q=selected_q, return_host_spill=bool(return_host_spill),
        out_spill=out_spill,
        _force_chi_subtile_2d=_force_chi_subtile_2d)


def precompile_chi0(wfns, quad, meta, mesh_xy, *, energy_reference=None, selected_q=None,
                    return_host_spill: bool = False,
                    _force_chi_subtile_2d: tuple[int, int] | None = None):
    """AOT lower+compile of the χ₀ minimax kernel at the real input shapes/shardings — warms the JAX in-process cache so the first ``compute_chi0`` call is execution-only; see docs/theory/bispinor-gw.md#dyson."""
    if len(np.asarray(quad.tau)) == 0:
        return  # compute_chi0 falls through to a static-zeros path — nothing to compile
    _run_minimax_chi(wfns, meta, mesh_xy,
                     _laplace_chi_args(wfns, quad, energy_reference),
                     compile_only=True, selected_q=selected_q,
                     return_host_spill=bool(return_host_spill),
                     _force_chi_subtile_2d=_force_chi_subtile_2d)


def _chi0_imag_ordered_kernel_args(wfns, quad, energy_reference):
    """Nodes/operands of the ordered imaginary-axis route (see below)."""
    if getattr(quad, "alpha_odd", None) is None:
        raise ValueError(
            "GATE chi0_imag_ordered_needs_odd_kernel: the ordered response "
            "received no odd quadrature weights.\n"
            "  got:  quad.alpha_odd = None\n"
            "  want: build_imag_probe_response_rule(..., with_odd_kernel = true)\n"
            "  why:  without odd weights the time-reversal-odd response "
            "channel is zero by construction\n"
            "  doc:  docs/theory/gn-ppm-nonhermitian.md")
    eref, vmax, cmin = _gap_edges(wfns, energy_reference)
    E_gap = cmin - vmax
    tau = np.asarray(quad.tau, dtype=np.float64)
    alpha = np.asarray(quad.alpha, dtype=np.float64)
    beta = np.asarray(quad.alpha_odd, dtype=np.float64)
    if tau.shape != alpha.shape or tau.shape != beta.shape:
        raise ValueError(
            "chi0_imag_ordered: tau, alpha and alpha_odd must share one "
            f"node axis; got {tau.shape}, {alpha.shape}, {beta.shape}")
    # gamma_l = -(alpha_l - i beta_l) e^{-tau_l E_gap}: the resolvent
    # -1/(x + i omega_p) of the kernel's OWN orientation (the -Delta pole,
    # docs/theory/gn-ppm-nonhermitian.md section 2).  The conjugate partner
    # receives conj(gamma) through the q-negated conjugate below.
    gamma = -(alpha - 1j * beta) * np.exp(-tau * E_gap)
    return _minimax_chi_operands(wfns, eref, vmax, cmin, tau, gamma)


def compute_chi0_imag_ordered(wfns, quad, meta, mesh_xy, *, q_neg_index,
                              energy_reference=0.0, selected_q=None,
                              return_host_spill: bool = False,
                              out_spill=None,
                              _force_chi_subtile_2d: tuple[int, int] | None = None):
    """χ₀(q; iω_p) with BOTH particle-hole orientations carrying their own frequency weight — the route for a deck whose measured time-reversal verdict is false; see docs/theory/bispinor-gw.md#dyson."""
    args = _chi0_imag_ordered_kernel_args(wfns, quad, energy_reference)
    nk = int(meta.nkx) * int(meta.nky) * int(meta.nkz)
    if selected_q is not None:
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="compute_chi0_imag_ordered")
        q_sel = _normalize_selected_q(
            selected_q, nk, caller="compute_chi0_imag_ordered")
        q_neg_sel = tuple(int(q_neg[q]) for q in q_sel)
        return _run_minimax_chi(
            wfns, meta, mesh_xy, args, complex_contour=True,
            selected_q=q_sel, q_neg_idx=q_neg_sel,
            return_host_spill=bool(return_host_spill),
            out_spill=out_spill,
            _force_chi_subtile_2d=_force_chi_subtile_2d)
    if return_host_spill or _force_chi_subtile_2d is not None:
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="compute_chi0_imag_ordered")
        return _run_minimax_chi(
            wfns, meta, mesh_xy, args, complex_contour=True,
            q_neg_idx=tuple(int(q) for q in q_neg),
            return_host_spill=bool(return_host_spill),
            out_spill=out_spill,
            _force_chi_subtile_2d=_force_chi_subtile_2d)
    F_q = _run_minimax_chi(wfns, meta, mesh_xy, args, complex_contour=True)
    # On the imaginary axis -conj(z) = z: the partner is the same sweep.
    qs, ps = _q_negation_pairs(
        q_neg_index, F_q.shape[0], caller="compute_chi0_imag_ordered", carrier_ref=F_q)
    return _complete_ordered_self(F_q, qs, ps)


def precompile_chi0_imag_ordered(wfns, quad, meta, mesh_xy, *,
                                 q_neg_index=None, energy_reference=None,
                                 selected_q=None,
                                 return_host_spill: bool = False,
                                 _force_chi_subtile_2d: tuple[int, int] | None = None):
    """AOT sibling of :func:`compute_chi0_imag_ordered` (compiles the exact
    same executable, including IBZ selection and ordered completion when
    ``selected_q`` is provided)."""
    if len(np.asarray(quad.tau)) == 0:
        return
    args = _chi0_imag_ordered_kernel_args(wfns, quad, energy_reference)
    q_sel = None
    q_neg_sel = None
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    nk = int(kgrid[0] * kgrid[1] * kgrid[2])
    if selected_q is not None:
        if q_neg_index is None:
            from symmetry_maps import q_negation_index
            q_neg_index = q_negation_index(kgrid)
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="precompile_chi0_imag_ordered")
        q_sel = _normalize_selected_q(
            selected_q, nk, caller="precompile_chi0_imag_ordered")
        q_neg_sel = tuple(int(q_neg[q]) for q in q_sel)
    elif return_host_spill or _force_chi_subtile_2d is not None:
        if q_neg_index is None:
            from symmetry_maps import q_negation_index
            q_neg_index = q_negation_index(kgrid)
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="precompile_chi0_imag_ordered")
        q_neg_sel = tuple(int(q) for q in q_neg)
    _run_minimax_chi(wfns, meta, mesh_xy, args, complex_contour=True,
                     compile_only=True, selected_q=q_sel, q_neg_idx=q_neg_sel,
                     return_host_spill=bool(return_host_spill),
                     _force_chi_subtile_2d=_force_chi_subtile_2d)


def _q_negation_operand(q_neg_index, nq, *, caller, carrier_ref=None):
    """Authenticate the full flat-q negation involution and place it as int32."""
    q_neg = np.asarray(q_neg_index)
    nq = int(nq)
    if (q_neg.shape != (nq,)
            or np.any(q_neg < 0) or np.any(q_neg >= nq)
            or not np.array_equal(q_neg[q_neg], np.arange(nq))):
        raise ValueError(
            f"{caller}: q_neg_index must be an involution over the full "
            f"flat-q axis [0, {nq}); got shape {q_neg.shape}.")
    arr = np.asarray(q_neg, dtype=np.int32)
    return _place_on_carrier(arr, carrier_ref) if carrier_ref is not None else jnp.asarray(arr)


def _q_negation_pairs(q_neg_index, nq, *, caller, carrier_ref=None):
    """Validate the flat-q involution and return disjoint ``(qs, ps)`` pairs with ``qs <= ps``."""
    q_neg = np.asarray(q_neg_index)
    nq = int(nq)
    if (q_neg.shape != (nq,)
            or np.any(q_neg < 0) or np.any(q_neg >= nq)
            or not np.array_equal(q_neg[q_neg], np.arange(nq))):
        raise ValueError(
            f"{caller}: q_neg_index must be an involution over the full "
            f"flat-q axis [0, {nq}); got shape {q_neg.shape}.")
    qs = np.nonzero(np.arange(nq) <= q_neg)[0].astype(np.int32)
    ps = q_neg[qs].astype(np.int32)
    if carrier_ref is not None:
        return _place_on_carrier(qs, carrier_ref), _place_on_carrier(ps, carrier_ref)
    return jnp.asarray(qs, dtype=jnp.int32), jnp.asarray(ps, dtype=jnp.int32)


@partial(jax.jit, donate_argnums=(0,))
def _complete_ordered(F_q_z, F_q_reflected, q_neg):
    """``F_q(z) + conj(F_{-q}(-conj(z)))``; donates ``F_q_z`` in place (distinct buffers)."""
    return F_q_z + jnp.conj(jnp.take(F_q_reflected, q_neg, axis=0))


@partial(jax.jit, donate_argnums=(0,))
def _complete_ordered_self(F_q, qs, ps):
    """In-place ``F_q + conj(F_{-q})`` over disjoint involution pairs ``(qs, ps)`` (1× peak)."""
    def _step(i, arr):
        q, p = qs[i], ps[i]
        fq = jax.lax.dynamic_slice_in_dim(arr, q, 1, axis=0)
        fp = jax.lax.dynamic_slice_in_dim(arr, p, 1, axis=0)
        nq_val = fq + jnp.conj(fp)
        np_val = fp + jnp.conj(fq)
        arr = jax.lax.dynamic_update_slice_in_dim(arr, nq_val, q, axis=0)
        return jax.lax.dynamic_update_slice_in_dim(arr, np_val, p, axis=0)
    return jax.lax.fori_loop(0, qs.shape[0], _step, F_q)


@partial(jax.jit, donate_argnums=(0, 1))
def _complete_ordered_pair(F_q_z, F_q_reflected, qs, ps):
    """In-place paired completion of ``(F_q(z), F_q(-conj(z)))`` over disjoint ``(qs, ps)``."""
    def _step(i, carry):
        a, b = carry
        q, p = qs[i], ps[i]
        aq = jax.lax.dynamic_slice_in_dim(a, q, 1, axis=0)
        ap = jax.lax.dynamic_slice_in_dim(a, p, 1, axis=0)
        bq = jax.lax.dynamic_slice_in_dim(b, q, 1, axis=0)
        bp = jax.lax.dynamic_slice_in_dim(b, p, 1, axis=0)
        a = jax.lax.dynamic_update_slice_in_dim(a, aq + jnp.conj(bp), q, axis=0)
        a = jax.lax.dynamic_update_slice_in_dim(a, ap + jnp.conj(bq), p, axis=0)
        b = jax.lax.dynamic_update_slice_in_dim(b, bq + jnp.conj(ap), q, axis=0)
        b = jax.lax.dynamic_update_slice_in_dim(b, bp + jnp.conj(aq), p, axis=0)
        return a, b
    return jax.lax.fori_loop(0, qs.shape[0], _step, (F_q_z, F_q_reflected))


def _chi0_contour_alpha_rows(tau, weight_rows, frequency_sign, z_values,
                             E_gap):
    """Complete contour weights for both independent-particle resolvents; see docs/theory/bispinor-gw.md#dyson."""
    tau = np.asarray(tau, dtype=np.complex128)
    weight_rows = np.asarray(weight_rows, dtype=np.complex128)
    frequency_sign = np.asarray(frequency_sign)
    z_values = np.asarray(z_values, dtype=np.complex128)
    if (tau.ndim != 1 or z_values.ndim != 1 or z_values.size == 0 or
            frequency_sign.shape != tau.shape or
            weight_rows.shape != (z_values.size, tau.size)):
        raise ValueError(
            "chi0 contour requires tau/sign (L,), z (n_out,), and "
            "weight_rows (n_out,L)")
    if not np.all(np.isin(frequency_sign, (-1, 1))):
        raise ValueError("chi0 contour frequency_sign must contain only +/-1")
    exponent = -tau[None, :] * (
        float(E_gap) - frequency_sign[None, :] * z_values[:, None])
    return -weight_rows * np.exp(exponent)


def _chi0_contour_kernel_args(wfns, tau, weight_rows, frequency_sign,
                              z_values, energy_reference):
    """Prepare complex-frequency rows and the existing sharded operands."""
    eref, vmax, cmin = _gap_edges(wfns, energy_reference)
    tau = np.asarray(tau, dtype=np.complex128)
    alpha_rows = _chi0_contour_alpha_rows(
        tau, weight_rows, frequency_sign, z_values, cmin - vmax)
    return _minimax_chi_operands(
        wfns, eref, vmax, cmin, tau,
        alpha_rows[0] if alpha_rows.shape[0] == 1 else alpha_rows,
    ), alpha_rows.shape[0]


def compute_chi0_contour(wfns, tau, weight_rows, frequency_sign, z_values,
                         meta, mesh_xy, *, energy_reference=0.0):
    """Evaluate several complex-frequency chi0 values in one node sweep; see docs/theory/bispinor-gw.md#dyson."""
    args, n_out = _chi0_contour_kernel_args(
        wfns, tau, weight_rows, frequency_sign, z_values, energy_reference)
    return _run_minimax_chi(wfns, meta, mesh_xy, args, n_out=n_out,
                            complex_contour=True)


def compute_chi0_contour_ordered(
    wfns,
    time,
    weights,
    z_values,
    meta,
    mesh_xy,
    *,
    q_neg_index,
    energy_reference=0.0,
    return_reflected=False,
):
    """Evaluate magnetic contour samples with both ordered orientations; see docs/theory/bispinor-gw.md#dyson."""
    time = np.asarray(time, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    z = np.asarray(z_values, dtype=np.complex128)
    if (time.ndim != 1 or time.size == 0 or weights.shape != time.shape
            or z.ndim != 1 or z.size == 0):
        raise ValueError(
            "compute_chi0_contour_ordered: time/weights must be nonempty "
            f"(L,) arrays and z_values a nonempty (n_z,) array; got "
            f"{time.shape}, {weights.shape}, {z.shape}.")
    if (not np.all(np.isfinite(time)) or not np.all(np.isfinite(weights))
            or not np.all(np.isfinite(z)) or np.any(time <= 0.0)
            or np.any(np.imag(z) <= 0.0)):
        raise ValueError(
            "GATE chi0_contour_ordered_domain: nodes and weights must be "
            "finite, every time node must be positive, and every z value "
            "must be finite with Im(z) > 0. FALSE case: the damped-line "
            "quadrature and upper-half-plane MPA samples satisfy all three "
            "conditions.")

    # The reflected point remains in the upper half plane.  Both rows use
    # the kernel's native ``-1/(z+Delta)`` orientation: negative imaginary
    # time, frequency sign -1, and weights -i*h.  This is the orientation
    # whose imaginary-axis limit is exactly compute_chi0_imag_ordered's
    # ``-(alpha-i*beta)`` carrier.  Their partner relation is applied only
    # after this single response-kernel invocation.
    z_sweep = np.concatenate((z, -np.conj(z)))
    tau = -1j * time
    signs = -np.ones(time.size, dtype=np.int8)
    weight_rows = np.broadcast_to(
        -1j * weights, (z_sweep.size, time.size))

    args, n_out = _chi0_contour_kernel_args(
        wfns, tau, weight_rows, signs, z_sweep, energy_reference)
    orientations = _run_minimax_chi(wfns, meta, mesh_xy, args, n_out=n_out,
                                    complex_contour=True)
    if not isinstance(orientations, tuple):  # n_out == 2*n_z >= 2
        orientations = (orientations,)

    ori = list(orientations)
    del orientations
    if not return_reflected:
        q_neg_jax = _q_negation_operand(
            q_neg_index, ori[0].shape[0],
            caller="compute_chi0_contour_ordered", carrier_ref=ori[0])
        completed = []
        for i in range(z.size):
            a, b = ori[i], ori[z.size + i]
            ori[i] = ori[z.size + i] = None
            completed.append(_complete_ordered(a, b, q_neg_jax))
            del a, b
        return completed[0] if z.size == 1 else tuple(completed)
    qs, ps = _q_negation_pairs(
        q_neg_index, ori[0].shape[0],
        caller="compute_chi0_contour_ordered", carrier_ref=ori[0])
    completed, reflected = [], []
    for i in range(z.size):
        a, b = ori[i], ori[z.size + i]
        ori[i] = ori[z.size + i] = None
        p_i, r_i = _complete_ordered_pair(a, b, qs, ps)
        completed.append(p_i)
        reflected.append(r_i)
        del a, b
    primary = completed[0] if z.size == 1 else tuple(completed)
    reflected_out = reflected[0] if z.size == 1 else tuple(reflected)
    return primary, reflected_out


# ----------------------------------------------------------------------------
# Finite-temperature Matsubara response (Fermi-Dirac occupations).
# The gapped producer above is its beta -> infinity instance on the same kernel.
# ----------------------------------------------------------------------------

#: Largest |f_kn - FD(e_kn)| the finite-temperature producer accepts; the Fermi-
#: Dirac owner never clamps its table, so this is a consistency bound, not a dial.
MATSUBARA_OCCUPATION_TOLERANCE = 1e-10

#: Endpoint fields the Matsubara producer can contract today.  Current carriers
#: (CT/TT) enter the same producer through this argument.
MATSUBARA_VERTICES = ("charge",)

#: SC hold bandwidth margin (eV) added to :func:`matsubara_rule` on SC runs so
#: minor map-to-map QP bandwidth drift reuses the same tau node count with zero
#: kernel recompiles.  One-shot GW runs with zero padding.
MATSUBARA_HOLD_PAD_EV = 4.0


def matsubara_rule(wfns, occupation_state, nu_indices, *, rel_tol,
                   bandwidth_pad_ev: float = 0.0, hold_session: dict | None = None):
    """Resolve beta, mu, the live band count and the service tau rule for one occupation state.

    Returns ``(beta, mu, live_stop, rule)``.  ``beta = 1 / smearing_width_ry`` of a
    Fermi-Dirac state (no deck key); ``live_stop`` is the chi band window end
    (``slices.cond.stop``); the rule is ``minimax.matsubara_response_rule`` over
    the live bandwidth.  Refuses any family but Fermi-Dirac and an occupation
    table that is not Fermi-Dirac at that (mu, beta).

    When ``hold_session`` (an SC quadrature session dict) is provided, the first
    map pads the bandwidth by ``MATSUBARA_HOLD_PAD_EV`` (4 eV) and caches the
    certified rule; subsequent maps whose live bandwidth stays within the held
    bandwidth reuse the exact rule (preserving ``len(rule["t"])`` and avoiding
    XLA recompiles).  One-shot calls (``hold_session=None, bandwidth_pad_ev=0``)
    are unchanged.
    """
    import minimax
    from common.units import RYD_TO_EV

    family = getattr(occupation_state, "smearing_family", None)
    if family != "fd":
        raise ValueError(
            "GATE chi0_matsubara_needs_fermi_dirac: the finite-temperature producer "
            "received a non-Fermi-Dirac occupation state.\n"
            f"  got:  occupation_state.smearing_family = {family!r}\n"
            "  want: 'fd' (beta = 1 / occ_smearing_width_ry)\n"
            "  why:  KMS bounds every tau factor only for Fermi-Dirac occupations; "
            "Methfessel-Paxton breaks it, and a step table is the gapped producer's beta -> infinity case\n"
            "  doc:  docs/architecture/fractional_chi0_response_face.md")
    beta = 1.0 / float(occupation_state.smearing_width_ry)
    mu = float(occupation_state.mu_ry)
    live_stop = int(wfns.slices.cond.stop)
    energies = np.asarray(jax.device_get(wfns.enk), dtype=np.float64)[:, :live_stop]
    occupied = np.asarray(jax.device_get(occupation_state.f_kn), dtype=np.float64)[:, :live_stop]
    if occupied.shape != energies.shape:
        raise ValueError(
            "GATE chi0_matsubara_occupation_extent: the occupation table does not "
            "cover the chi band window.\n"
            f"  got:  f_kn[:, :{live_stop}] {occupied.shape} against enk {energies.shape}\n"
            "  want: one occupation per (k, band) of wfns.enk up to slices.cond.stop\n"
            "  why:  every tau factor is rebuilt from these energies and checked "
            "against this table")
    fermi_dirac = np.exp(-np.logaddexp(0.0, beta * (energies - mu)))
    mismatch = float(np.max(np.abs(occupied - fermi_dirac)))
    if not mismatch <= MATSUBARA_OCCUPATION_TOLERANCE:
        raise ValueError(
            "GATE chi0_matsubara_occupations: the occupation table is not Fermi-Dirac "
            "at the state's (mu, beta).\n"
            f"  got:  max|f - FD| = {mismatch!r} over the chi band window\n"
            f"  want: <= {MATSUBARA_OCCUPATION_TOLERANCE!r}\n"
            "  why:  the tau factors are rebuilt from energies; a different table would "
            "describe another state")
    raw_bw = float(energies.max() - energies.min())
    if hold_session is not None:
        key = (tuple(int(n) for n in nu_indices), float(beta), float(rel_tol))
        held = hold_session.get(key)
        if held is not None and raw_bw <= float(held["bandwidth_ry"]):
            return beta, mu, live_stop, held["rule"]
        pad_ev = float(bandwidth_pad_ev) if float(bandwidth_pad_ev) > 0.0 else MATSUBARA_HOLD_PAD_EV
        bw = raw_bw + pad_ev / RYD_TO_EV
        rule = minimax.matsubara_response_rule(beta, bw, nu_indices, rel_tol=rel_tol)
        hold_session[key] = {"bandwidth_ry": bw, "rule": rule}
        return beta, mu, live_stop, rule
    bw = raw_bw + (float(bandwidth_pad_ev) / RYD_TO_EV if float(bandwidth_pad_ev) > 0.0 else 0.0)
    rule = minimax.matsubara_response_rule(beta, bw, nu_indices, rel_tol=rel_tol)
    return beta, mu, live_stop, rule


def compute_chi0_matsubara(wfns, meta, mesh_xy, *, occupation_state, nu_indices,
                           rel_tol, vertex="charge", ordered=False):
    """chi0(q; i nu_n) at bosonic Matsubara frequencies from one finite-temperature tau sweep; see docs/architecture/fractional_chi0_response_face.md.

    ``nu_n = 2 pi n / beta`` with ``beta = 1 / smearing_width_ry`` of a Fermi-Dirac
    occupation state.  Every Green factor is KMS-bounded, ``f e^{(e-mu)tau}`` and
    ``(1-f) e^{-(e-mu)tau}`` in (0, 1] for tau in [0, beta]: no mask, no energy
    partition, no subtraction, and ``f_m - f_n`` (including the Fermi-surface
    ``-df/de`` at ``n = 0``) appears only after the transform.  Exact at the
    Matsubara points only.  ``vertex`` names the endpoint field (``"charge"``
    today).  ``ordered=True`` returns the physical orientation ``FT_q[chi]``
    (time reversal measured broken); otherwise the incumbent trace.  Returns
    one flat-q ``(nq, mu, mu)`` array per index (a tuple for several), sharded
    ``P(None, 'x', 'y')``.
    """
    if vertex not in MATSUBARA_VERTICES:
        raise ValueError(
            "GATE chi0_matsubara_vertex: got vertex "
            f"{vertex!r}; want one of {MATSUBARA_VERTICES}; why: current carriers "
            "enter this producer once their endpoint fields are gated")
    hold_session = getattr(meta, "matsubara_rule_session", None)
    if hold_session is None and getattr(meta, "tangential_response_rules", None) is not None:
        hold_session = meta.tangential_response_rules.setdefault("matsubara", {})
    beta, mu, live_stop, rule = matsubara_rule(
        wfns, occupation_state, nu_indices, rel_tol=rel_tol,
        hold_session=hold_session)
    carrier = wfns.green_parent if wfns.green_parent is not None else wfns
    weights = -np.asarray(rule["weights"], dtype=np.complex128)
    n_out = int(weights.shape[0])
    rep = NamedSharding(mesh_xy, P())
    nodes = MinimaxNodes(
        t=device_put_process_local_cached(np.asarray(rule["t"], dtype=np.complex128), rep),
        alpha=device_put_process_local_cached(
            np.asarray(weights[0] if n_out == 1 else weights, dtype=np.complex128), rep))
    ensure_jax_compile_cache()
    from .subtile_stream import is_psi_nmu_sharding
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    psi_mun_in = carrier.psi_nmu if carrier.psi_mun is None else carrier.psi_mun
    left_is_nmu = (carrier.psi_mun is None) or is_psi_nmu_sharding(psi_mun_in)
    kernel = _get_chi_minimax_kernel(
        mesh_xy, kgrid, n_out=n_out, occupations="fermi_dirac", ordered=ordered,
        left_is_nmu=left_is_nmu, **_chi_parent_face_kwargs(wfns))
    values = kernel(
        nodes, psi_mun_in, carrier.psi_nmu, carrier.enk,
        carrier.band_mask(slice(0, live_stop)),
        device_put_process_local_cached(np.asarray(beta, dtype=np.float64), rep),
        device_put_process_local_cached(np.asarray(mu, dtype=np.float64), rep))
    return values[0] if n_out == 1 else values


def _require_current_chi_endpoints(wfns_left, wfns_right):
    """Authenticate the paired raw-parent face, spin and band extents."""
    if wfns_left.layout != wfns_right.layout:
        raise ValueError(
            "compute_no_pair_dirac_current_block endpoint layouts differ: "
            f"{wfns_left.layout!r} vs {wfns_right.layout!r}")
    if wfns_left.layout not in ("face", "axis"):
        raise ValueError(
            "compute_no_pair_dirac_current_block requires "
            "the canonical face layout")
    if wfns_right.slices != wfns_left.slices or tuple(
            wfns_right.enk.shape) != tuple(wfns_left.enk.shape):
        raise ValueError(
            "chi endpoint bundles must share band slices and energy-table "
            f"shape; got left={wfns_left.slices}/{wfns_left.enk.shape}, "
            f"right={wfns_right.slices}/{wfns_right.enk.shape}")
    left, right = wfns_left.green_parent, wfns_right.green_parent
    if left is None or right is None:
        raise ValueError("Four-current response requires two raw-parent carriers.")
    if left.psi_mun.shape[1] != 4 or right.psi_nmu.shape[2] != 4:
        raise ValueError("Four-current vertices require four spin components.")
    return left, right


def compute_no_pair_dirac_current_blocks(
    wfns_left, wfns_right, quad, meta, mesh_xy, *,
    vertex_pairs, energy_reference=0.0,
):
    """Integrate one centroid-family class with shared Greens and return q-IBZ blocks."""
    left, right = _require_current_chi_endpoints(wfns_left, wfns_right)
    ensure_jax_compile_cache()
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))

    s = wfns_left.slices
    enk_v = wfns_left.enk[:, s.val]
    enk_c = wfns_left.enk[:, s.cond]
    eref = 0.0 if energy_reference is None else float(energy_reference)
    enk_v_host = np.asarray(jax.device_get(enk_v), dtype=np.float64) - eref
    enk_c_host = np.asarray(jax.device_get(enk_c), dtype=np.float64) - eref
    vmax = float(np.max(enk_v_host))
    cmin = float(np.min(enk_c_host))
    E_gap = cmin - vmax

    tau = np.asarray(quad.tau, dtype=np.float64)
    # Fold the one-orientation prefactor (-exp(-τ·E_gap)) into alpha.  The
    # kernel adds the exact forward and reverse ordered transitions before
    # the final q FFT; retaining the historical -2 here would double count.
    alpha_chi = -1.0 * np.asarray(quad.alpha, dtype=np.float64) * np.exp(-tau * E_gap)
    rep = NamedSharding(mesh_xy, P())
    nodes = MinimaxNodes(
        t=device_put_process_local_cached(np.asarray(tau, dtype=np.complex128), rep),
        alpha=device_put_process_local_cached(np.asarray(alpha_chi, dtype=np.complex128), rep),
    )

    from .wavefunction_bundle import green_face_kernel_kwargs
    left_shape = green_face_kernel_kwargs(wfns_left)["face_shape"]
    right_shape = green_face_kernel_kwargs(wfns_right)["face_shape"]
    kernel = _get_chi_minimax_kernel(
        mesh_xy, kgrid, layout=left.layout, face_shape=left_shape,
        right_face_shape=right_shape, vertex_pairs=vertex_pairs,
        k_unfold_plan=(left.plan, right.plan))
    mask_v = left.plan.parent_rows(wfns_left.band_mask(s.val))
    mask_c = left.plan.parent_rows(wfns_left.band_mask(s.cond))
    if eref == 0.0:
        left_enk = left.enk
    else:
        left_enk = _place_on_carrier(
            np.asarray(jax.device_get(left.enk), dtype=np.dtype(left.enk.dtype)) - eref,
            left.enk, cached=False)
    args = (nodes, left.psi_mun, right.psi_nmu, mask_v, mask_c,
            left_enk,
            device_put_process_local_cached(np.asarray(vmax, dtype=np.float64), rep),
            device_put_process_local_cached(np.asarray(cmin, dtype=np.float64), rep))
    from common.gamma_matrices import gamma_perm_phase
    vertices = []
    for A, B in vertex_pairs:
        perm_l, phase_l = gamma_perm_phase(A)
        perm_r, phase_r = gamma_perm_phase(B)
        vertices.append((
            device_put_process_local_cached(np.asarray(perm_l, dtype=np.int32), rep),
            device_put_process_local_cached(np.conj(np.asarray(phase_l, dtype=np.complex128)), rep),
            device_put_process_local_cached(np.asarray(perm_r, dtype=np.int32), rep),
            device_put_process_local_cached(np.conj(np.asarray(phase_r, dtype=np.complex128)), rep),
        ))
    full = kernel(*args, tuple(vertices))
    rows = device_put_process_local_cached(np.asarray(left.plan.sym.q_irr_full_idx, dtype=np.int32), rep)
    return tuple(_take_q_rows_jit(block, rows) for block in full)


@jax.jit
def _take_q_rows_jit(block, rows):
    return jnp.take(block, rows, axis=0)


_WARD_SUBTRACTED_NO_PAIR = "ward_subtracted_no_pair"

STATIC_PHOTON_NO_PAIR_MODEL = NO_PAIR_DIRAC_CURRENT_MODEL


@partial(jax.jit, donate_argnums=(0,))
def _subtract_static_tt_contact(chi_tt):
    """Subtract the Γ contact on q-IBZ before its typed star transport."""
    corrected = chi_tt - chi_tt[0:1]
    # Make the q=0 cancellation structural rather than roundoff-dependent.
    return corrected.at[0].set(jnp.zeros_like(corrected[0]))


def compute_experimental_no_pair_photon_chi0(
    wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout, *,
    current_contact: str = _WARD_SUBTRACTED_NO_PAIR,
    energy_reference=0.0,
):
    """Build all sixteen no-pair blocks with an experimental TT proxy; see docs/architecture/four_current_wiring.md (Stage 3a)."""
    from .photon_layout import pack_photon_operator

    layout.assert_mesh(mesh_xy)
    if current_contact != _WARD_SUBTRACTED_NO_PAIR:
        raise ValueError(
            "full static photon response currently requires "
            f"current_contact={_WARD_SUBTRACTED_NO_PAIR!r}; "
            f"got {current_contact!r}")
    if (wfns_charge.layout != wfns_transverse.layout
            or wfns_charge.layout not in ("face", "axis")):
        raise ValueError(
            "full four-current response requires matching face or axis layouts "
            "for charge and transverse endpoint bundles; "
            f"got {wfns_charge.layout!r}/{wfns_transverse.layout!r}")
    from .wavefunction_bundle import padded_centroid_extent
    n_c = padded_centroid_extent(wfns_charge)
    n_t = padded_centroid_extent(wfns_transverse)
    if (n_c != layout.carrier_extent(0) or
            n_t != layout.carrier_extent(1)):
        raise ValueError(
            "photon layout padded extents do not match wavefunction "
            f"bundles: layout C/T=({layout.carrier_extent(0)},"
            f"{layout.carrier_extent(1)}), wfns C/T=({n_c},{n_t})")
    nq = len(wfns_charge.green_parent.plan.sym.q_irr_full_idx)
    families = (wfns_charge, wfns_transverse,
                wfns_transverse, wfns_transverse)
    classes = tuple(tuple((A, B) for A in left for B in right)
                    for left in ((0,), (1, 2, 3)) for right in ((0,), (1, 2, 3)))
    pending_classes = iter(classes)
    blocks = {}

    def get_block(A, B):
        if not blocks:
            pairs = next(pending_classes)
            values = compute_no_pair_dirac_current_blocks(
                families[A], families[B], quad, meta, mesh_xy,
                vertex_pairs=pairs, energy_reference=energy_reference)
            blocks.update(zip(pairs, values))
        chi_ab = blocks.pop((A, B))
        if A and B:
            return _subtract_static_tt_contact(chi_ab)
        return chi_ab

    order = tuple(pair for pairs in classes for pair in pairs)
    return pack_photon_operator(get_block, nq, layout, mesh_xy, block_order=order)


#: Provenance of the unscreened-current packed body.  The bare-transverse
#: family declares NO current response model: the fifteen current blocks of
#: chi are zero, not approximated.
STATIC_PHOTON_BARE_CURRENT_MODEL = "bare_breit_no_current_response_v1"
STATIC_PHOTON_BARE_CURRENT_CONTACT = "none: current channels unscreened"


@dataclass(frozen=True)
class StaticPhotonResponse:
    """Declared no-pair full-body static photon response and provenance."""

    layout: object
    V_packed: jax.Array
    W_packed: jax.Array
    current_contact: str
    #: The approximation stamp: ``gamma_completed_*`` when the Gamma-cell
    #: completion ran, ``DEBUG_headless_*`` under ``head_correction = off``
    #: (see :func:`compute_static_photon_response`).  Required: no
    #: constructor may leave it at a default naming a mode that no longer
    #: exists.
    approximation: str
    head_completion: object | None = None
    current_model: str = STATIC_PHOTON_NO_PAIR_MODEL
    qgrid_policy: object = None
    family_plans: tuple = ()


def photon_blocks_full_q(packed, keys, *, layout, family_plans, qgrid_policy, stream=False):
    """Restore each source once and apply the canonical Lorentz mixing for one class.

    ``stream`` restores one source block at a time and mixes it into ``keys``
    before the next, so the live full-q tiles are the keys' plus one source
    (a one-block panel of TT: 2 tiles, not the class's 9 restored sources).
    """
    from symmetry_maps import unfold_isdf_operator, mix_lorentz_blocks
    from symmetry_maps import bgw_integer_q_to_fractional
    from .photon_layout import photon_block_view
    a, b = map(bool, keys[0])
    if any((bool(A), bool(B)) != (a, b) for A, B in keys):
        raise ValueError("A photon restore must contain one endpoint shape class.")
    left, right = family_plans[a], family_plans[b]
    sym, mesh, policy = left.sym, left.mesh_xy, qgrid_policy
    qfrac = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, policy.kgrid)
    pairs = tuple((C, D) for C in ((1, 2, 3) if a else (0,))
                  for D in ((1, 2, 3) if b else (0,)))
    parent_blocks = jnp.stack([photon_block_view(packed, layout, C, D, mesh)
                               for C, D in pairs])

    def restore(source):
        return unfold_isdf_operator(
            source, irr_idx=sym.irr_idx_q, sym_idx=policy.unfold_sym_idx,
            sym_perm=left.sym_perm, L_table=left.L_table,
            right_sym_perm=right.sym_perm, right_L_table=right.L_table,
            q_irr_frac=qfrac, mesh_xy=mesh, n_sym_spatial=policy.n_sym_spatial,
            axis_local_sym_perm=left.centroid_local_perm,
            right_axis_local_sym_perm=right.centroid_local_perm)

    if stream:
        total = None
        for i, pair in enumerate(pairs):
            mixed = mix_lorentz_blocks({pair: restore(parent_blocks[i])}, sym=sym,
                                       sym_idx=policy.unfold_sym_idx, mesh_xy=mesh, keys=keys)
            total = mixed if total is None else {k: total[k] + mixed[k] for k in total}
            # The next source is restored only after this one is mixed in.
            total, parent_blocks = jax.lax.optimization_barrier((total, parent_blocks))
        yield from total.items()
        return
    restored = jax.lax.map(restore, parent_blocks)
    sources = {pair: restored[i] for i, pair in enumerate(pairs)}
    yield from mix_lorentz_blocks(sources, sym=sym, sym_idx=policy.unfold_sym_idx,
                                 mesh_xy=mesh, keys=keys).items()


_photon_charge_restore_cache: list = []


def _get_photon_charge_restore(layout, family_plans, policy):
    """Cached JIT restore of full-zone CC block for :func:`photon_charge_for_restart`."""
    plans = tuple(family_plans)
    for entry_layout, entry_plans, entry_policy, fn in _photon_charge_restore_cache:
        if entry_layout is layout and entry_plans == plans and entry_policy is policy:
            return fn

    @jax.jit
    def restore(packed):
        return next(photon_blocks_full_q(
            packed, ((0, 0),), layout=layout,
            family_plans=plans, qgrid_policy=policy))[1]

    if len(_photon_charge_restore_cache) >= 8:
        _photon_charge_restore_cache.pop(0)
    _photon_charge_restore_cache.append((layout, plans, policy, restore))
    return restore


def photon_charge_for_restart(response, meta):
    """Capture screened CC on its producer q parents for I/O.

    Returns ``(restore, head)``: ``restore()`` is the whole-zone CC block,
    called by the writer only when the file stores the full zone; a wedge
    file stores the captured parents and nothing restores them here.

    The charge block is a scalar Lorentz component with packed centroid axes.
    Its Gamma completion is already in the operator; a consumer must not add
    another screened rank-one head. The bare interaction remains the separate
    canonical GW body, so its bare head is retained in the scalar receipt.
    """
    from symmetry_maps import bgw_integer_q_to_fractional
    from .photon_layout import photon_block_view
    from .restart_q_storage import deposit_pre_unfold
    from .head_correction import HeadSample, HeadResponseKind

    plan = response.family_plans[0]
    sym, policy = plan.sym, response.qgrid_policy
    parents = photon_block_view(
        response.W_packed, response.layout, 0, 0, plan.mesh_xy)
    deposit_pre_unfold(
        "W0_qmunu", parents, n_rmu_logical=int(meta.n_rmu),
        q_irr_frac=bgw_integer_q_to_fractional(
            sym.q_irr_kgrid_int, policy.kgrid),
        irr_idx_q=sym.irr_idx_q, sym_idx_q=policy.unfold_sym_idx,
        sym_perm=plan.sym_perm, L_table=plan.L_table,
        n_sym_spatial=policy.n_sym_spatial, mu_basis=meta.mu_basis)

    restore = _get_photon_charge_restore(
        response.layout, response.family_plans, policy)

    completion = response.head_completion
    head = HeadSample(
        vc0=(complex(completion.bare_D_mean[0, 0])
             if completion is not None else 0.0j),
        wcoul0=0.0j, omega=0.0j, S_cart=None,
        source=("packed photon CC: screened Gamma completion embedded in body"
                if completion is not None else "packed photon CC: head_correction=off"),
        response_kind=(HeadResponseKind.FULL_LOCAL_FIELDS
                       if completion is not None else HeadResponseKind.OFF))
    return (lambda: restore(response.W_packed)), head


def _load_static_photon_hall(
    config, meta, mesh_xy, wfn, wfn_fingerprint_binding, *,
    screen_current: bool, print_fn=print,
):
    """Load/authenticate the optional Hall artifact and gate its model; see docs/architecture/four_current_wiring.md (Stage 3b)."""
    hall_path = str(config.paths.static_gauge_hall_file).strip()
    if not hall_path:
        log.info(
            "  [photon head] Hall term: sigma_H = 0 (no "
            "static_gauge_hall_file named).  For a Chern-trivial "
            "insulator the static Hall coefficient is exactly zero; "
            "supply the artifact from get_dipole_mtxels "
            "--static-gauge-hall-only to include a measured value.")
        return None

    from file_io.static_gauge_head import load_static_gauge_hall_artifact
    from gw.qsgw_head import head_hall_operator_stamps
    hall = load_static_gauge_hall_artifact(
        hall_path,
        mesh_xy=mesh_xy,
        wfn=wfn,
        expected_band_start=int(meta.b_id_0),
        expected_band_stop=int(meta.b_id_4_chi_user),
        expected_nk_tot=int(meta.nk_tot),
        expected_operator=head_hall_operator_stamps(config, meta=meta),
        wfn_fingerprint_binding=wfn_fingerprint_binding,
    )
    sigma_h = np.asarray(jax.device_get(hall.sigma_H), dtype=np.float64)
    if not bool(screen_current) and np.any(sigma_h != 0.0):
        raise ValueError(
            "GATE packed_bare_transverse_hall_unavailable: a nonzero Hall "
            "artifact has no channel in the bare-transverse model.\n"
            f"  got:  static_gauge_hall_file = {hall_path}, "
            f"sigma_H = {sigma_h.tolist()} bohr^-1\n"
            "  want: an authenticated artifact with sigma_H = [0, 0, 0], "
            "an unnamed static_gauge_hall_file, or "
            "bispinor_gw = full_static_cohsex\n"
            "  why:  bare_transverse declares chi_TT = chi_CT = 0, hence "
            "W_CT = 0 at every finite q; a nonzero Gamma-only CT/TC block "
            "would not be a limit of that model\n"
            "  doc:  docs/input_reference.md, static_gauge_hall_file.")
    if jax.process_index() == 0:
        suffix = (
            " (exact zero is compatible with bare_transverse)"
            if not bool(screen_current) else "")
        log.info(
            "  [photon head] Hall term: sigma_H = "
            f"{sigma_h.tolist()} bohr^-1 from authenticated {hall_path}"
            f"{suffix}")
    return hall


def _resolve_static_photon_policy(
        config, screen_current, dyson_solver, W_charge, wfn, photon_g0_vectors,
        wf_binding_charge, wf_binding_transverse, wfn_fingerprint_binding, wfns_charge,
        wfns_transverse, meta, mesh_xy, print_fn):
    """Produce the validated photon head policy and authenticated Hall input."""
    from .gw_config import (
        BispinorGWMode, HeadCorrection,
        coerce_bispinor_gw_mode, packed_bare_transverse_route,
        packed_photon_screens_current)
    if config is None:
        raise ValueError(
            "packed static photon response requires the run config: the "
            "head policy, the photon mode and the Hall artifact path are "
            "read from it, never defaulted here")
    head_policy = config.head.correction
    if head_policy not in (HeadCorrection.OFF, HeadCorrection.FULL):
        raise ValueError(
            "packed static photon response accepts only head_correction="
            f"full (the default) or the DEBUG value off; got {head_policy!r}")
    coupled_head = head_policy is HeadCorrection.FULL
    photon_mode = coerce_bispinor_gw_mode(
        getattr(config, "bispinor_gw", BispinorGWMode.BARE_TRANSVERSE))
    screen_current = bool(screen_current)
    if screen_current != packed_photon_screens_current(config):
        raise ValueError(
            "packed static photon response received screen_current="
            f"{screen_current} for bispinor_gw={photon_mode.value!r}; the "
            "selector is resolved once by "
            "gw_config.packed_photon_screens_current and must not be "
            "restated at the call site")
    if not screen_current:
        if photon_mode is not BispinorGWMode.BARE_TRANSVERSE:
            raise ValueError(
                "the unscreened-current packed route serves only "
                f"bare_transverse; got {photon_mode.value!r}")
        route_taken, route_reason = packed_bare_transverse_route(config)
        if not route_taken:
            raise ValueError(
                "packed static photon response reached with "
                f"bispinor_gw={photon_mode.value!r} outside its envelope: "
                f"{route_reason}")
        if W_charge is None:
            raise ValueError(
                "the packed bare-transverse route requires the incumbent "
                "scalar W(omega=0) on the charge block; refusing to build a "
                "second charge screening owner here")
    elif photon_mode is not BispinorGWMode.FULL_STATIC_COHSEX:
        raise ValueError(
            "packed static photon response received bispinor_gw="
            f"{photon_mode.value!r}")
    elif W_charge is not None:
        raise ValueError(
            "full_static_cohsex screens the charge block inside the packed "
            "Dyson solve; an external W_charge would be ignored")
    hall = None
    if coupled_head:
        if (wfn is None or photon_g0_vectors is None
                or wf_binding_charge is None
                or wf_binding_transverse is None
                or wfn_fingerprint_binding is None):
            raise ValueError(
                "the packed static photon completion requires the fresh "
                "WFN, four Gamma vectors, and both wavefunction-basis "
                "bindings")
        for binding, carrier, role in (
                (wf_binding_charge, wfns_charge, "charge"),
                (wf_binding_transverse, wfns_transverse, "transverse")):
            if (binding.wavefunctions is not carrier
                    or binding.receipt.role != role):
                raise ValueError(
                    f"packed static photon {role} wavefunction binding does "
                    "not name the supplied carrier")
        hall = _load_static_photon_hall(
            config, meta, mesh_xy, wfn, wfn_fingerprint_binding,
            screen_current=screen_current, print_fn=print_fn)
    else:
        log.warning(
            "Gamma-cell head disabled by head_correction=off on the packed "
            "static photon route",
            extra=message(
                "photon_head_off",
                lines=("the packed static photon V and W keep a zero q=Gamma, "
                       "G=0 slot: no bare <D> insertion, no charge S00/wing "
                       "head, no Hall term",
                       "a k-grid convergence / debugging setting, NOT a "
                       "production calculation"),
                fix="head_correction = full"))
    return coupled_head, screen_current, hall, head_policy


def _read_static_photon_body(
        wfns_charge, wfns_transverse, meta, bispinor_v_q_path, mesh_xy, mu_bases):
    """Produce the parent-family plans, q policy and packed bare photon operator."""
    from .photon_layout import (
        PhotonBasisLayout, pack_photon_channel_vectors, photon_block_view,
        pack_photon_operator)
    from .v_q_bispinor import (ZERO_TILES)
    from file_io.restart_bundle import (BispinorVqReader)
    plans = (wfns_charge.green_parent.plan, wfns_transverse.green_parent.plan)
    sym = plans[0].sym
    from .qgrid_symmetry import qgrid_trs_policy_for
    policy = qgrid_trs_policy_for(
        sym=sym, irr_idx_q=sym.irr_idx_q, sym_idx_q=sym.sym_idx_q,
        kgrid=tuple(meta.kgrid), n_sym_spatial=plans[0].n_sym_spatial,
        context="packed photon response")
    nq = len(sym.q_irr_full_idx)
    from symmetry_maps import bgw_integer_q_to_fractional
    qfrac = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, meta.kgrid)
    with BispinorVqReader(bispinor_v_q_path, mesh_xy, mu_bases=mu_bases,
                         family_plans=plans) as reader:
        if reader.n_q_total != nq:
            raise ValueError("Photon V and response disagree on q-IBZ extent.")
        layout = PhotonBasisLayout.from_centroid_extents(
            plans[0].n_centroid_packed, plans[1].n_centroid_packed, mesh_xy,
            packed=True)
        V_packed = pack_photon_operator(
            lambda A, B: None if (A, B) in ZERO_TILES else reader.get_tile(A, B),
            nq, layout, mesh_xy)
    return plans, sym, policy, nq, layout, V_packed


def _report_static_photon_body(
        screen_current, current_contact, head_policy, layout, nq, print_fn):
    """Report the resolved photon model and resident operator size."""
    if jax.process_index() == 0:
        # MEASURED at the site, per lane C's design note: the packed body is
        # the resident carrier of BOTH modes and is new to the bare route.
        n_packed = int(layout.packed_extent)
        n_ranks = max(int(jax.process_count()), 1)
        body_bytes = 16.0 * nq * n_packed * n_packed / n_ranks
        log.info(
            "  [photon response] DECLARED no-pair model "
            "Psi=(Psi_L,(alpha_FS/2)*sigma.p*Psi_L), "
            "j=c*Psi^dagger*alpha*Psi; "
            + ("bubble-screened Breit; "
               f"current_contact={current_contact}; "
               if screen_current else
               "BARE Breit (chi_TT = chi_CT = 0: no current blocks, no "
               "packed Dyson solve); ")
            + f"head_correction={head_policy.value}")
        log.debug(
            f"  [photon response] packed body N_packed={n_packed} "
            f"(n_C={layout.carrier_extent(0)} + 3*n_T="
            f"{layout.carrier_extent(1)}), nq={nq}: "
            f"{body_bytes / 1e9:.4f} GB/rank resident for EACH of V and W")


def _screen_static_photon_body(
        screen_current, wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout,
        current_contact, energy_reference, V_packed, distrib_la_batched_route, W_charge,
        sym, nq, dyson_solver, print_fn):
    """Produce the screened packed operator on the existing photon basis."""
    from .photon_layout import (
        PhotonBasisLayout, pack_photon_channel_vectors, photon_block_view,
        pack_photon_operator)
    from .v_q_bispinor import (ZERO_TILES)
    from file_io.restart_bundle import (BispinorVqReader)
    if screen_current:
        chi_packed = compute_experimental_no_pair_photon_chi0(
            wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout,
            current_contact=current_contact,
            energy_reference=energy_reference)

        W_packed = solve_w(
            V_packed, chi_packed, meta, mesh_xy,
            dyson_solver=dyson_solver,
            # Direct sum of already-padded C/T channel blocks: unlike the
            # scalar carrier, this space has no one logical prefix to mask.
            n_rmu_logical=int(layout.packed_extent),
            distrib_la_batched_route=distrib_la_batched_route)
        # The bare Hartree/exchange stage that follows does not depend on W
        # and could otherwise begin allocating its Green/operator workspaces
        # while the asynchronous distributed LU still owns A, RHS and donated
        # chi.  Finish the response here, inside its timing/lifetime boundary.
        W_packed.block_until_ready()
    else:
        # chi_TT = chi_CT = 0 makes the packed Dyson equation block diagonal:
        #     W_packed = diag((1 - D_00 chi_00)^-1 D_00, D_TT),  W_CT = 0.
        # Neither the fifteen current blocks of chi nor the (n_C + 3 n_T)^2
        # solve is built.  The CC block was solved by the incumbent scalar
        # owner at n_C; the rest of W is V, block for block, through the sole
        # packer -- one local write per block, no gather.
        # The screened branch checks this inside
        # compute_experimental_no_pair_photon_chi0; the bare branch builds no
        # chi, so assert it here rather than let photon_sigma fail on a
        # block/bundle shape mismatch several stages later.
        from .wavefunction_bundle import padded_centroid_extent
        n_c = padded_centroid_extent(wfns_charge)
        n_t = padded_centroid_extent(wfns_transverse)
        if (n_c != layout.carrier_extent(0) or n_t != layout.carrier_extent(1)):
            raise ValueError(
                "photon layout padded extents do not match wavefunction "
                f"bundles: layout C/T=({layout.carrier_extent(0)},"
                f"{layout.carrier_extent(1)}), wfns C/T=({n_c},{n_t})")
        # Screening keeps W on its q wedge, the rows of sym.q_irr_full_idx.
        import dataclasses as _dc
        from common import collectives as _coll
        from file_io.restart_bundle import is_disk_v_source as _is_disk_v
        from .cohsex_sigma import interaction_operator

        W_op = interaction_operator(W_charge)
        _w_vals = W_op.values
        _temp_w_dev = None
        if _coll.is_host_spill(_w_vals):
            if hasattr(_w_vals, "is_deleted") and _w_vals.is_deleted():
                raise ValueError(
                    "GATE static_photon_w_charge_missing: host-staged W_charge spill "
                    "is empty or already released; supply a live static charge W(0)."
                )
            _temp_w_dev = _coll.restore_any_host_spill(_w_vals, consume=False)
            W_op = _dc.replace(W_op, values=_temp_w_dev)
        elif _is_disk_v(_w_vals):
            _temp_w_dev = _w_vals.materialize_device()
            W_op = _dc.replace(W_op, values=_temp_w_dev)
        W_cc = None
        try:
            W_cc = (W_op.values if np.array_equal(np.asarray(W_op.full_rows),
                                                  np.asarray(sym.q_irr_full_idx))
                    else jnp.take(W_op.unfold(mesh_xy), jnp.asarray(sym.q_irr_full_idx), axis=0))
            expected_cc = layout.block_shape(nq, 0, 0)
            if tuple(W_cc.shape) != expected_cc:
                raise ValueError(
                    "the packed bare-transverse route needs the incumbent scalar "
                    f"W on the CC block: expected {expected_cc} from the photon "
                    f"layout, got {tuple(W_cc.shape)}.  The charge centroid "
                    "padding of the scalar and packed paths must agree.")
            W_cc = jax.lax.with_sharding_constraint(
                W_cc.astype(V_packed.dtype),
                NamedSharding(mesh_xy, P(None, "x", "y")))

            def _bare_W_block(A, B):
                if (int(A), int(B)) == (0, 0):
                    return W_cc
                if (int(A), int(B)) in ZERO_TILES:
                    # Coulomb-gauge zero: V_CT = 0 and chi_CT = 0, so W_CT = 0.
                    return None
                return photon_block_view(V_packed, layout, A, B, mesh_xy)

            W_packed = pack_photon_operator(
                _bare_W_block, nq, layout, mesh_xy)
            W_packed.block_until_ready()
        finally:
            if W_cc is not None and W_cc is not _w_vals:
                _coll.release_host_spill(W_cc)
            if _temp_w_dev is not None and _temp_w_dev is not _w_vals:
                _coll.release_host_spill(_temp_w_dev)
            del W_cc, _temp_w_dev
    # This packed path bypasses screening._gate_w, so apply its two valid
    # static stage invariants here through the shared sanity owner.  Full-q
    # scalar reciprocity is deliberately not borrowed: Lorentz current
    # channels transform as vectors and require their own derived relation.
    from common import sanity
    sanity.refuse_nonfinite("static packed photon W", W_packed)
    if not sanity.check_hermitian(
            "static packed photon W[q=0]", W_packed[0], rtol=1.0e-6,
            always=True):
        raise ValueError(
            "static packed photon W[q=0] failed the canonical Hermiticity "
            "gate before coupled head/body folding")
    return W_packed


def _complete_static_photon_head(
        coupled_head, V_packed, W_packed, wfns_charge, config, mesh_xy, wfn, meta, layout,
        hall, wfn_fingerprint_binding, photon_g0_vectors, plans, print_fn):
    """Produce the Gamma-completed photon operators and their completion receipt."""
    from common import sanity
    from .photon_layout import (
        PhotonBasisLayout, pack_photon_channel_vectors, photon_block_view,
        pack_photon_operator)
    head_completion = None
    if coupled_head:
        from vcoul import (
            CoulombGeometry, get_kernel, slab_minibz_photon_cubature)
        from .head_correction import complete_static_slab_photon_q0
        from .static_gauge_response import (
            build_static_photon_head_response)

        response = build_static_photon_head_response(
            wfns_charge,
            input_dir=config.input_dir,
            mesh=mesh_xy,
            wfn=wfn,
            meta=meta,
            config=config,
            layout=layout,
            hall_transaction=hall,
            wfn_fingerprint_binding=wfn_fingerprint_binding,
        )
        if len(photon_g0_vectors) != 4:
            raise ValueError(
                "the packed static photon completion requires four "
                "literal-Gamma vectors")
        # The Γ rows in the photon operator's Cartesian blocks, from the
        # fit-basis G=0 vectors (the one rotation owner).
        from .photon_direct_head import packed_gamma_vectors
        g0_X, g0_Y = packed_gamma_vectors(
            photon_g0_vectors, layout, mesh_xy,
            current_basis_rows=meta.current_basis_rows)
        geometry = CoulombGeometry.from_wfn(wfn)
        cubature = slab_minibz_photon_cubature(
            get_kernel(2), geometry, tuple(int(v) for v in meta.kgrid))
        V_packed, W_packed, head_completion = (
            complete_static_slab_photon_q0(
                V_packed, W_packed, response, g0_X, g0_Y, cubature,
                mesh_xy=mesh_xy, family_plans=plans))
        jax.block_until_ready((V_packed, W_packed))
        sanity.refuse_nonfinite(
            "Gamma-completed static photon V", V_packed)
        sanity.refuse_nonfinite(
            "Gamma-completed static photon W", W_packed)
        log.info(
            "  [photon head] Gamma-cell completion applied: bare <D> "
            "into V, charge S00/wing head into W; hall_source="
            f"{response.hall_source}; ward={head_completion.ward_residual:.3e}, "
            f"hermiticity={head_completion.hermiticity_residual:.3e}, "
            "dyson_forward_bound="
            f"{head_completion.max_dyson_forward_error_bound:.3e}")
    return V_packed, W_packed, head_completion


def compute_static_photon_response(
    wfns_charge, wfns_transverse, quad, bispinor_v_q_path,
    meta, mesh_xy, *,
    screen_current: bool,
    mu_bases,
    W_charge=None,
    wfn=None,
    config=None,
    photon_g0_vectors=None,
    wf_binding_charge=None,
    wf_binding_transverse=None,
    wfn_fingerprint_binding=None,
    current_contact: str = _WARD_SUBTRACTED_NO_PAIR,
    energy_reference=0.0,
    dyson_solver: str = "local",
    distrib_la_batched_route: str = "batch_reshard",
    print_fn=print,
) -> StaticPhotonResponse:
    """Produce the static photon response; see docs/architecture/four_current_wiring.md (Stage 3a)."""
    (coupled_head, screen_current, hall, head_policy) = _resolve_static_photon_policy(
        config, screen_current, dyson_solver, W_charge, wfn, photon_g0_vectors,
        wf_binding_charge, wf_binding_transverse, wfn_fingerprint_binding, wfns_charge,
        wfns_transverse, meta, mesh_xy, print_fn)
    (plans, sym, policy, nq, layout, V_packed) = _read_static_photon_body(
        wfns_charge, wfns_transverse, meta, bispinor_v_q_path, mesh_xy, mu_bases)
    _report_static_photon_body(
        screen_current, current_contact, head_policy, layout, nq, print_fn)
    (W_packed) = _screen_static_photon_body(
        screen_current, wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout,
        current_contact, energy_reference, V_packed, distrib_la_batched_route, W_charge,
        sym, nq, dyson_solver, print_fn)
    (V_packed, W_packed, head_completion) = _complete_static_photon_head(
        coupled_head, V_packed, W_packed, wfns_charge, config, mesh_xy, wfn, meta, layout,
        hall, wfn_fingerprint_binding, photon_g0_vectors, plans, print_fn)

    if screen_current:
        return StaticPhotonResponse(
            layout=layout, V_packed=V_packed, W_packed=W_packed,
            current_contact=current_contact,
            qgrid_policy=policy, family_plans=plans,
            head_completion=head_completion,
            current_model=STATIC_PHOTON_NO_PAIR_MODEL,
            approximation=(
                "gamma_completed_no_pair_static_photon_v1"
                if coupled_head
                else "DEBUG_headless_no_pair_static_photon_v1"),
        )
    return StaticPhotonResponse(
        layout=layout, V_packed=V_packed, W_packed=W_packed,
        current_contact=STATIC_PHOTON_BARE_CURRENT_CONTACT,
        qgrid_policy=policy, family_plans=plans,
        head_completion=head_completion,
        current_model=STATIC_PHOTON_BARE_CURRENT_MODEL,
        approximation=(
            "gamma_completed_bare_transverse_photon_v1"
            if coupled_head
            else "DEBUG_headless_bare_transverse_photon_v1"),
    )


def chi_band_stop(meta, wfns):
    """Local end of the chi0/W band sum: ``Meta.b_id_4_chi_user - b0``.

    The one owner of the chi band window for the finite-occupation routes
    (the logical top, no mesh pad; the tangential bank's census reads the
    same edge).  None when ``meta`` carries no band edges: the whole carrier.
    """
    top = getattr(meta, "b_id_4_chi_user", None)
    return None if top is None else int(top) - int(wfns.slices.b0)


def _occupation_support_slices(occupations, band_stop=None):
    """Smallest contiguous f and (1-f) band supports inside the chi band window; see docs/architecture/fractional_chi0_response_face.md.

    ``band_stop`` (:func:`chi_band_stop`) ends both supports at the chi band
    sum's top; None reads every band of the table.
    """
    occ = np.asarray(jax.device_get(occupations), dtype=np.float64)
    if occ.ndim != 2:
        raise ValueError(
            "fractional contour occupations must have shape (nk, nb), got "
            + str(occ.shape))
    if band_stop is not None:
        occ = occ[:, :int(band_stop)]
    f_support = np.any(band_in_occupation_window(occ), axis=0)
    u_support = np.any(band_in_occupation_window(1.0 - occ), axis=0)
    if not np.any(f_support) or not np.any(u_support):
        raise ValueError(
            "fractional contour chi0 needs at least one band with a nonzero "
            "float64 weight on each side (gw.efermi.band_in_occupation_window); "
            "check the occupation table")
    f_idx = np.flatnonzero(f_support)
    u_idx = np.flatnonzero(u_support)
    return (
        slice(int(f_idx[0]), int(f_idx[-1]) + 1),
        slice(int(u_idx[0]), int(u_idx[-1]) + 1),
    )


def _chi0_fractional_contour_args(
    wfns,
    time_nodes,
    weight_rows,
    z_values,
    occupations,
    energy_reference,
    band_stop=None,
):
    """Prepare final band weights on the occupied and unoccupied support windows."""
    time_nodes = np.asarray(time_nodes, dtype=np.float64)
    z_values = np.asarray(z_values, dtype=np.complex128)
    if time_nodes.ndim != 1 or time_nodes.size == 0:
        raise ValueError(
            "fractional contour time_nodes must be a nonempty 1-D array")
    if not np.all(np.isfinite(time_nodes)) or np.any(time_nodes < 0.0):
        raise ValueError(
            "fractional contour time_nodes must be finite and nonnegative")
    if z_values.ndim != 1 or z_values.size == 0:
        raise ValueError(
            "fractional contour z_values must be a nonempty 1-D array")
    if np.any(z_values.imag <= 0.0):
        raise ValueError(
            "fractional retarded contour requires Im(z) > 0; static chi0 is "
            "compute_chi0_matsubara at nu_indices=(0,)")

    weights = np.asarray(weight_rows, dtype=np.complex128)
    if weights.ndim == 1:
        if weights.shape != time_nodes.shape:
            raise ValueError(
                "fractional contour 1-D weights must match time_nodes")
        weights = np.broadcast_to(
            weights[None, :], (z_values.size, time_nodes.size))
    if weights.shape != (z_values.size, time_nodes.size):
        raise ValueError(
            "fractional contour weights must have shape (n_z, n_time)")
    projection_rows = weights * np.exp(
        1j * z_values[:, None] * time_nodes[None, :])

    occ_full = wfns.occ if occupations is None else occupations
    if tuple(occ_full.shape) != tuple(wfns.enk.shape):
        raise ValueError(
            "fractional contour occupation shape {} does not match energies "
            "{}".format(occ_full.shape, wfns.enk.shape))
    f_slice, u_slice = _occupation_support_slices(occ_full, band_stop)
    eref = 0.0 if energy_reference is None else float(energy_reference)
    # Invert occupations before masking so excluded bands retain zero weight.
    nb_full = int(wfns.slices.nb_full)
    idx = np.arange(nb_full)
    occ_h = np.asarray(jax.device_get(occ_full), dtype=np.float64)
    f_ind = ((idx >= f_slice.start) & (idx < f_slice.stop)).astype(np.float64)
    u_ind = ((idx >= u_slice.start) & (idx < u_slice.stop)).astype(np.float64)
    occ_f_h = np.ascontiguousarray(occ_h * f_ind[None, :], dtype=np.float64)
    occ_u_h = np.ascontiguousarray((1.0 - occ_h) * u_ind[None, :], dtype=np.float64)
    ref = wfns.enk
    t_d = _place_on_carrier(np.asarray(time_nodes, dtype=np.float64), ref)
    proj_d = _place_on_carrier(np.asarray(projection_rows, dtype=np.complex128), ref, cached=False)
    eref_d = _place_on_carrier(np.asarray(eref, dtype=np.float64), ref)
    carrier = wfns.green_parent
    if carrier is not None:
        # Raw parents: the packed parent faces and the parents' rows of
        # the (star-invariant) energy and weight tables; the kernel built
        # with the matching ``k_unfold_plan`` transports G to full k.
        plan = carrier.plan
        occ_f_face = _place_on_carrier(occ_f_h, ref, cached=False)
        occ_u_face = _place_on_carrier(occ_u_h, ref, cached=False)
        args = (
            t_d,
            proj_d,
            carrier.psi_nmu if carrier.psi_mun is None else carrier.psi_mun,
            carrier.psi_nmu,
            carrier.enk,
            plan.parent_rows(occ_f_face),
            plan.parent_rows(occ_u_face),
            eref_d,
        )
        return args, z_values.size
    args = (
        t_d,
        proj_d,
        wfns.psi_nmu if wfns.psi_mun is None else wfns.psi_mun,
        wfns.psi_nmu,
        wfns.enk,
        _place_on_carrier(occ_f_h, ref, cached=False),
        _place_on_carrier(occ_u_h, ref, cached=False),
        eref_d,
    )
    return args, z_values.size


def compute_chi0_contour_fractional(
    wfns,
    time_nodes,
    weight_rows,
    z_values,
    meta,
    mesh_xy,
    *,
    occupations=None,
    energy_reference=0.0,
    ordered=False,
):
    """Evaluate retarded finite-occupation chi0 at complex frequencies; see docs/architecture/fractional_chi0_response_face.md.

    ``ordered=True`` (time reversal measured broken) returns the physical
    orientation ``FT_q[chi]`` on every full-grid row; the incumbent trace,
    ``FT_q[chi^T]``, is kept bit for bit otherwise (equal under time reversal).
    """
    ensure_jax_compile_cache()
    from .subtile_stream import is_psi_nmu_sharding
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    args, n_out = _chi0_fractional_contour_args(
        wfns,
        time_nodes,
        weight_rows,
        z_values,
        occupations,
        energy_reference,
        chi_band_stop(meta, wfns),
    )
    left_is_nmu = (args[2] is args[3]) or is_psi_nmu_sharding(args[2])
    kernel = _get_chi_fractional_contour_kernel(
        mesh_xy, kgrid, n_out, ordered=ordered, left_is_nmu=left_is_nmu,
        **_chi_parent_face_kwargs(wfns))
    values = kernel(*args)
    return values[0] if n_out == 1 else values


# ============================================================================
# Exact finite-occupation response — active-sliced, q-vectorized face kernel
# ============================================================================
#
def _fractional_pair_scan_face(
    psi_mun, psi_nmu, kmq_rows, energies, occupations, z_values, *,
    nb_full, occ_lo, occ_hi, unocc_lo, unocc_hi, tile,
    unfold_x=None, unfold_y=None, k_unfold_plan=None, ordered=False,
    left_is_nmu=False, across_perm=None,
):
    """Exact active-sliced band-pair response ``(f_a - f_b) / (e_a - e_b + z)`` over all q rows.

    Restricts the scan to the exact support ``[occ_lo, occ_hi) x [unocc_lo, unocc_hi)`` plus its
    transposed rectangle (masking the overlap square so every active pair has multiplicity 1 and
    all ``(core, core)`` / ``(empty, empty)`` zero-weight pairs are skipped).  Unfolds and gathers
    each wavefunction band tile ONCE across all ``q`` rows (``kmq_rows`` ``[nq, nk]``).
    ``ordered=True`` returns ``FT_q[chi]`` (caller supplies the ``-q`` inverse-permutation map and
    conjugation moves to the ``mu`` density); ``ordered=False`` keeps ``FT_q[chi^T]``.
    """
    nk = int(energies.shape[0])
    nq = int(kmq_rows.shape[0])
    nmu_y_loc = int(psi_nmu.shape[3])
    nmu_x_loc = nmu_y_loc if left_is_nmu else int(psi_mun.shape[2])
    shard_w_y = int(psi_nmu.shape[1]) if left_is_nmu else int(psi_mun.shape[3])
    shard_w_x = int(psi_nmu.shape[1])
    y_idx = jax.lax.axis_index('y')
    x_idx = jax.lax.axis_index('x')

    def _children(tile_psi, tables):
        if tables is None:
            return tile_psi
        return k_unfold_plan.unfold_face(tile_psi, spin_axis=1, mu_axis=2, tables=tables)

    def _gather_mun(g_lo):
        global_band = g_lo + jnp.arange(tile, dtype=jnp.int32)
        if shard_w_y == nb_full:
            return jnp.take(psi_mun, jnp.clip(global_band, 0, nb_full - 1), axis=3)
        owns = (global_band // shard_w_y) == y_idx
        local_idx = jnp.clip(global_band - y_idx * shard_w_y, 0, shard_w_y - 1)
        gathered = jnp.where(owns[None, None, None, :], jnp.take(psi_mun, local_idx, axis=3), 0)
        return jax.lax.psum(gathered, 'y')  # exact-reduce: masked gather, one owner per band

    def _gather_nmu(g_lo):
        global_band = g_lo + jnp.arange(tile, dtype=jnp.int32)
        if shard_w_x == nb_full:
            gathered = jnp.take(psi_nmu, jnp.clip(global_band, 0, nb_full - 1), axis=1)
        else:
            owns = (global_band // shard_w_x) == x_idx
            local_idx = jnp.clip(global_band - x_idx * shard_w_x, 0, shard_w_x - 1)
            gathered = jnp.where(owns[None, :, None, None], jnp.take(psi_nmu, local_idx, axis=1), 0)
            gathered = jax.lax.psum(gathered, 'x')  # exact-reduce: masked gather, one owner per band
        return jnp.transpose(gathered, (0, 2, 3, 1))

    def _gather_xy(g_lo):
        if left_is_nmu:
            y_tile = _gather_nmu(g_lo)
            x_tile = (y_tile if across_perm is None
                      else jax.lax.ppermute(y_tile, ("x", "y"), perm=across_perm))
            return _children(x_tile, unfold_x), _children(y_tile, unfold_y)
        return _children(_gather_mun(g_lo), unfold_x), _children(_gather_nmu(g_lo), unfold_y)

    nt_occ = (int(occ_hi) - int(occ_lo) + tile - 1) // tile
    nt_unocc = (int(unocc_hi) - int(unocc_lo) + tile - 1) // tile
    need_b = max(int(energies.shape[1]), int(occ_lo) + nt_occ * tile, int(unocc_lo) + nt_unocc * tile)
    pad = max(0, need_b - int(energies.shape[1]))
    e_pad = jnp.pad(energies, ((0, 0), (0, pad))) if pad else energies
    f_pad = jnp.pad(occupations, ((0, 0), (0, pad))) if pad else occupations
    z = jnp.asarray(z_values, dtype=jnp.complex128)

    def _rect_contrib(pa_x, pb_x, pa_y, pb_y, ea, eb, fa, fb, mask):
        de = ea[:, :, None] - eb[:, None, :]
        df = fa[:, :, None] - fb[:, None, :]
        weights = jnp.where(mask[None, None, :, :],
                            df[None, :, :, :] / (de[None, :, :, :] + z[:, None, None, None]), 0.0)
        dx = jnp.einsum("ksma,ksmb->kmab", pa_x, jnp.conj(pb_x), optimize=True)
        dy = jnp.einsum("ksna,ksnb->knab", pa_y, jnp.conj(pb_y), optimize=True)
        if ordered:
            return jnp.einsum("zkab,kmab,knab->zmn", weights, jnp.conj(dx), dy, optimize=True)
        return jnp.einsum("zkab,kmab,knab->zmn", weights, dx, jnp.conj(dy), optimize=True)

    zero = jnp.zeros((nq, z.size, nmu_x_loc, nmu_y_loc), dtype=jnp.complex128)

    def _outer(acc, ia_step):
        ia = int(occ_lo) + ia_step * tile
        ga = ia + jnp.arange(tile, dtype=jnp.int32)
        valid_a = ga < int(occ_hi)
        a_x, a_y = _gather_xy(ia)
        ea = jax.lax.dynamic_slice(e_pad, (jnp.int32(0), ia), (nk, tile))
        fa = jax.lax.dynamic_slice(f_pad, (jnp.int32(0), ia), (nk, tile))

        def _inner(acc_in, ib_step):
            ib = int(unocc_lo) + ib_step * tile
            gb = ib + jnp.arange(tile, dtype=jnp.int32)
            valid_b = gb < int(unocc_hi)
            b_x, b_y = _gather_xy(ib)
            eb = jax.lax.dynamic_slice(e_pad, (jnp.int32(0), ib), (nk, tile))
            fb = jax.lax.dynamic_slice(f_pad, (jnp.int32(0), ib), (nk, tile))
            mask1 = valid_a[:, None] & valid_b[None, :]
            in_r1 = ((gb[:, None] >= int(occ_lo)) & (gb[:, None] < int(occ_hi))
                     & (ga[None, :] >= int(unocc_lo)) & (ga[None, :] < int(unocc_hi)))
            mask2 = (valid_b[:, None] & valid_a[None, :]) & (~in_r1)

            def _over_q(_, item):
                prev, row = item
                c1 = _rect_contrib(
                    a_x, jnp.take(b_x, row, axis=0), a_y, jnp.take(b_y, row, axis=0),
                    ea, jnp.take(eb, row, axis=0), fa, jnp.take(fb, row, axis=0), mask1)
                c2 = _rect_contrib(
                    b_x, jnp.take(a_x, row, axis=0), b_y, jnp.take(a_y, row, axis=0),
                    eb, jnp.take(ea, row, axis=0), fb, jnp.take(fa, row, axis=0), mask2)
                return None, prev + c1 + c2

            _, acc_next = jax.lax.scan(_over_q, None, (acc_in, kmq_rows), unroll=1)
            return acc_next, None

        acc_out, _ = jax.lax.scan(_inner, acc, jnp.arange(nt_unocc, dtype=jnp.int32), unroll=1)
        return acc_out, None

    chi_qz, _ = jax.lax.scan(_outer, zero, jnp.arange(nt_occ, dtype=jnp.int32), unroll=1)
    return jnp.swapaxes(chi_qz, 0, 1) / jnp.sqrt(jnp.asarray(nk, jnp.float64))


_PARENT_UNFOLD_OPERANDS = {}


def _parent_face_unfold_operands(plan, mesh_xy):
    """Place the eight typed parent-unfold tables from host data on their declared mesh axes."""
    key = (id(plan), _mesh_key(mesh_xy))
    hit = _PARENT_UNFOLD_OPERANDS.get(key)
    if hit is not None:
        return hit
    t = plan.wavefunction_unfold_tables()
    from common.collectives import device_put_process_local
    rep = lambda spec: NamedSharding(mesh_xy, spec)
    ops = (
        device_put_process_local(np.asarray(t["irr_idx"], np.int32), rep(P(None))),
        device_put_process_local(np.asarray(t["sym_idx"], np.int32), rep(P(None))),
        device_put_process_local(np.asarray(t["k_irr_frac"], np.float64), rep(P(None, None))),
        device_put_process_local(np.asarray(t["spin_action_full"], np.complex128), rep(P(None, None, None))),
        device_put_process_local(np.asarray(t["local_perm"], np.int32), rep(P(None, "x"))),
        device_put_process_local(np.asarray(t["L_table"], np.float64), rep(P(None, "x", None))),
        device_put_process_local(np.asarray(t["local_perm"], np.int32), rep(P(None, "y"))),
        device_put_process_local(np.asarray(t["L_table"], np.float64), rep(P(None, "y", None))),
    )
    hit = (ops, int(t["n_sym_spatial"]))
    _PARENT_UNFOLD_OPERANDS[key] = hit
    return hit


_PARENT_UNFOLD_SPECS = (P(None), P(None), P(None, None), P(None, None, None),
                        P(None, "x"), P(None, "x", None),
                        P(None, "y"), P(None, "y", None))


def _unfold_tables_from_operands(irr, sym, kfrac, U, perm_x, L_x, perm_y, L_y,
                                 n_sym_spatial):
    common = dict(irr_idx=irr, sym_idx=sym, k_irr_frac=kfrac,
                  spin_action_full=U, n_sym_spatial=n_sym_spatial)
    return (dict(common, local_perm=perm_x, L_table=L_x),
            dict(common, local_perm=perm_y, L_table=L_y))


def _get_chi_fractional_q_kernel_face(
    mesh_xy: Mesh, *, nb_full: int, occ_lo: int, occ_hi: int, unocc_lo: int, unocc_hi: int,
    pair_tile: int, n_z: int, n_q: int, k_unfold_plan=None, layout="face", ordered=False,
    left_is_nmu: bool = False,
):
    """Cached active-sliced, q-vectorized fractional-occupation response kernel."""
    from jax import shard_map
    from common.wfn_layout import psi_specs
    from .subtile_stream import _require_square_mesh, _transpose_partner_perm
    PSI_NMU_SPEC, PSI_MUN_SPEC = psi_specs(layout)

    tile = int(pair_tile)
    ordered = bool(ordered)
    left_is_nmu = bool(left_is_nmu)
    key = ("direct_fractional_q_face", _mesh_key(mesh_xy), int(nb_full),
           int(occ_lo), int(occ_hi), int(unocc_lo), int(unocc_hi),
           tile, int(n_z), int(n_q), id(k_unfold_plan), layout, ordered, left_is_nmu)
    hit = _chi_minimax_kernel_cache.get(key)
    if hit is not None:
        return hit

    across_perm = None
    if left_is_nmu:
        p = _require_square_mesh(mesh_xy, "_get_chi_fractional_q_kernel_face")
        if p > 1:
            across_perm = _transpose_partner_perm(p)

    n_sym_spatial = 0 if k_unfold_plan is None else int(k_unfold_plan.n_sym_spatial)

    def _local(psi_mun, psi_nmu, kmq_rows, energies, occupations, z_values, *tables):
        unfold_x, unfold_y = (
            (None, None) if k_unfold_plan is None
            else _unfold_tables_from_operands(*tables, n_sym_spatial=n_sym_spatial))
        return _fractional_pair_scan_face(
            psi_mun, psi_nmu, kmq_rows, energies, occupations, z_values,
            nb_full=nb_full, occ_lo=occ_lo, occ_hi=occ_hi,
            unocc_lo=unocc_lo, unocc_hi=unocc_hi, tile=tile,
            unfold_x=unfold_x, unfold_y=unfold_y,
            k_unfold_plan=k_unfold_plan, ordered=ordered,
            left_is_nmu=left_is_nmu, across_perm=across_perm)

    in_specs = (PSI_NMU_SPEC if left_is_nmu else PSI_MUN_SPEC, PSI_NMU_SPEC,
                P(None, None), P(None, None),
                P(None, None), P(None)) + (() if k_unfold_plan is None else _PARENT_UNFOLD_SPECS)
    kernel = jax.jit(shard_map(
        _local, mesh=mesh_xy, in_specs=in_specs,
        out_specs=P(None, None, "x", "y"), check_vma=False))
    _chi_minimax_kernel_cache[key] = kernel
    return kernel


def occupation_support_bandwidth(energies_kn_ry, occupations_kn, band_stop=None):
    """Largest transition energy over the occupation supports inside the chi band window, Ry; see docs/architecture/fractional_chi0_response_face.md."""
    e = np.asarray(jax.device_get(energies_kn_ry), dtype=np.float64)
    f_slice, u_slice = _occupation_support_slices(occupations_kn, band_stop)
    return float(np.max(e[:, u_slice]) - np.min(e[:, f_slice]))


def compute_chi0_direct_fractional(
    wfns,
    z_values,
    meta,
    mesh_xy,
    *,
    occupation_state,
    kminq_rows,
    nb_logical=None,
    progress_fn=None,
    ordered=False,
):
    """Exact finite-occupation chi0 at selected nonzero complex frequencies; see docs/architecture/fractional_chi0_response_face.md."""
    e_host = np.asarray(jax.device_get(wfns.enk), dtype=np.float64)
    f_all_host = np.asarray(jax.device_get(occupation_state.f_kn), dtype=np.float64)
    if f_all_host.shape != e_host.shape:
        raise ValueError(
            f"direct fractional chi occupations {f_all_host.shape} do not match energies {e_host.shape}")
    if int(e_host.shape[0]) != int(meta.nk_tot):
        raise ValueError(
            f"direct fractional chi has nk={e_host.shape[0]}, expected meta.nk_tot={meta.nk_tot}")
    nb = int(e_host.shape[1])
    nb_log = nb if nb_logical is None else int(nb_logical)
    if not (0 < nb_log <= nb):
        raise ValueError(f"direct fractional chi needs 0 < nb_logical <= {nb}; got {nb_logical}")
    kmq = np.asarray(kminq_rows, dtype=np.int32)
    if kmq.ndim != 2 or kmq.shape[1] != int(e_host.shape[0]):
        raise ValueError(
            f"direct fractional chi kminq_rows must have shape (n_q, nk={e_host.shape[0]}); got {kmq.shape}")
    if ordered:
        if not np.all(np.sort(kmq, axis=1) == np.arange(kmq.shape[1])[None, :]):
            raise ValueError(
                "GATE direct_fractional_ordered_rows: got a kminq row that is "
                "not a permutation of the full k grid; want one full-grid "
                "k-q map per q row; why: the physical orientation gathers "
                "the -q row through the inverse permutation")
        kmq = np.argsort(kmq, axis=1, kind="stable").astype(np.int32)
    z = np.asarray(z_values, dtype=np.complex128)
    if z.ndim != 1 or not z.size or not np.all(np.isfinite(z)):
        raise ValueError("direct fractional chi z_values must be a finite nonempty vector")
    if np.any(z == 0.0):
        raise ValueError(
            "GATE direct_fractional_needs_nonzero_z: the band-pair scan "
            "evaluates chi0 at nonzero frequencies only.\n"
            f"  got:  z_values = {z!r}\n"
            "  want: every z != 0 (the MPA metal near-origin sample)\n"
            "  why:  static chi0 has one producer, compute_chi0_matsubara at "
            "nu_indices=(0,) (Fermi-Dirac), whose tau factors carry the "
            "Fermi-surface -df/dE without a divided difference\n"
            "  doc:  docs/architecture/fractional_chi0_response_face.md")
    nb_full = int(wfns.slices.nb_full)
    if nb_full < nb:
        raise ValueError(
            f"compute_chi0_direct_fractional(layout='face'): the loaded face carrier "
            f"covers only {nb_full} bands, fewer than the {nb} in energies/occupations")
    from .subtile_stream import is_psi_nmu_sharding
    carrier = wfns.green_parent
    plan = None if carrier is None else carrier.plan
    psi_mun_raw, psi_nmu_in = (
        (wfns.psi_mun, wfns.psi_nmu) if carrier is None
        else (carrier.psi_mun, carrier.psi_nmu))
    left_is_nmu = (psi_mun_raw is None) or is_psi_nmu_sharding(psi_mun_raw)
    psi_mun_in = psi_nmu_in if psi_mun_raw is None else psi_mun_raw
    f_host = f_all_host[:, :nb_log]
    occ_cols = np.nonzero(np.any(np.abs(f_host) > 0.0, axis=0))[0]
    unocc_cols = np.nonzero(np.any(np.abs(1.0 - f_host) > 0.0, axis=0))[0]
    if occ_cols.size == 0 or unocc_cols.size == 0:
        nmu_y = int(psi_nmu_in.shape[3])
        nmu_x = nmu_y if left_is_nmu else int(psi_mun_in.shape[2])
        zshape = (int(kmq.shape[0]), nmu_x, nmu_y) if z.size == 1 else (int(z.size), int(kmq.shape[0]), nmu_x, nmu_y)
        zspec = P(None, "x", "y") if z.size == 1 else P(None, None, "x", "y")
        zsharding = NamedSharding(mesh_xy, zspec)
        local_z = tuple(int(s) for s in zsharding.shard_shape(zshape))
        if int(np.prod(local_z, dtype=np.int64)) * 16 <= (16 << 20):
            buf = np.zeros(local_z, dtype=np.complex128)
            return device_put_process_tiles(zshape, zsharding, lambda _idx: buf)
        return _cached_sharded_c128_zeros_program(mesh_xy, zshape, z.size != 1)()
    occ_lo, occ_hi = int(occ_cols[0]), int(occ_cols[-1]) + 1
    unocc_lo, unocc_hi = int(unocc_cols[0]), int(unocc_cols[-1]) + 1
    bpad = nb_full - nb
    rep = NamedSharding(mesh_xy, P())
    e_full_h = np.pad(e_host, ((0, 0), (0, bpad))) if bpad else e_host
    f_full_h = np.pad(f_all_host, ((0, 0), (0, bpad))) if bpad else f_all_host
    e_full = device_put_process_local(np.ascontiguousarray(e_full_h), rep)
    f_full = device_put_process_local(np.ascontiguousarray(f_full_h), rep)
    tables = () if plan is None else _parent_face_unfold_operands(plan, mesh_xy)[0]
    kernel = _get_chi_fractional_q_kernel_face(
        mesh_xy, nb_full=nb_full, occ_lo=occ_lo, occ_hi=occ_hi,
        unocc_lo=unocc_lo, unocc_hi=unocc_hi, pair_tile=_FRACTIONAL_PAIR_TILE,
        n_z=z.size, n_q=kmq.shape[0], k_unfold_plan=plan, layout=wfns.layout,
        ordered=ordered, left_is_nmu=left_is_nmu)
    started = time.monotonic()
    values = kernel(psi_mun_in, psi_nmu_in,
                    device_put_process_local_cached(kmq, rep),
                    e_full, f_full,
                    device_put_process_local_cached(z, rep), *tables)
    if progress_fn is not None:
        values.block_until_ready()
        progress_fn(len(kmq), len(kmq), time.monotonic() - started)
    return values[0] if z.size == 1 else values


@lru_cache(maxsize=16)
def _cached_sharded_c128_zeros_program(mesh_xy: Mesh, zshape: tuple[int, ...], is_4d: bool):
    """Cached zero-array producer for empty-occupation fractional-contour early exit."""
    zspec = P(None, None, "x", "y") if is_4d else P(None, "x", "y")
    zsharding = NamedSharding(mesh_xy, zspec)
    return jax.jit(
        lambda: jnp.zeros(zshape, dtype=jnp.complex128),
        out_shardings=zsharding,
    )


def precompile_solve_w(V_q, chi0_q, meta, mesh_xy, *, dyson_solver=None,
                       n_rmu_logical=None,
                       distrib_la_batched_route: str = "batch_reshard",
                       pref=None, axis=None,
                       v_slice_fn=None, on_q_solved=None,
                       pass_v_to_callback: bool = False,
                       host_staged_tier: int | None = None):
    """AOT lower+compile of the W-solve jit (``solve_w``'s arguments); see docs/theory/bispinor-gw.md#dyson."""
    ensure_jax_compile_cache()
    n_logical = _require_w_operand_geometry(
        chi0_q if V_q is None else V_q, chi0_q, meta, mesh_xy,
        n_rmu_logical=n_rmu_logical, axis=axis)
    if meta is None and pref is None:
        raise ValueError("precompile_solve_w: meta=None needs pref= (χ₀'s prefactor)")
    from common import collectives
    v_spilled = (V_q is not None) and collectives.is_host_spill(V_q)
    chi_spilled = collectives.is_host_spill(chi0_q)
    will_stage = bool(v_spilled or chi_spilled or v_slice_fn is not None or on_q_solved is not None)
    tier = 2 if (will_stage or (host_staged_tier is not None and int(host_staged_tier) > 0)) else 0
    nq_arg = int(chi0_q.shape[0])
    solve_fn, pref = _resolve_w_solve_fn(
        meta, mesh_xy, n_rmu=chi0_q.shape[1],
        n_rmu_logical=n_logical, dyson_solver=dyson_solver,
        distrib_la_batched_route=distrib_la_batched_route,
        pref=pref, nq=None if meta is not None else nq_arg,
        stack=nq_arg, host_staged_tier=tier,
        keep_v_live=bool(pass_v_to_callback))
    # Host-staged solves run 1-q via Python loops over spills, and the DISTRIBUTED
    # plan is a plain function around chunked jits + one FFI call, not a single jit.
    if will_stage or not hasattr(solve_fn, "lower"):
        return
    solve_fn.lower(V_q, chi0_q, pref).compile()
