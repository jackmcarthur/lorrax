"""Cached χ₀ minimax, fractional-contour, 2D sub-tile, and four-current response kernels."""
from ffi import _services
_services.ensure_on_path()
from distrib_la import mesh_key as _mesh_key
import math
import weakref
from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import numpy as np

from common.log import get_logger

log = get_logger(__name__)

from common.collectives import (
    device_put_process_local,
    device_put_process_local_cached,
)
from .minimax_screening import MinimaxNodes
from .subtile_stream import _COMPILED, _STREAM_KERNELS, _STREAM_PROGRAMS


# ============================================================================
# Cache and sharding registry
# ============================================================================

_chi_minimax_kernel_cache: dict = {}


class _WeakPlanKey:
    """Identity-keyed weakref wrapper usable even for unhashable weakrefable plans."""

    __slots__ = ("_ref", "_hash")

    def __init__(self, obj):
        self._ref = weakref.ref(obj)
        self._hash = object.__hash__(self._ref)

    def __call__(self):
        return self._ref()

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if not isinstance(other, _WeakPlanKey):
            return False
        a, b = self._ref(), other._ref()
        return (a is not None) and (a is b)


def _plan_weak_token(plan):
    """Return ``(token, live_plans)`` using weakrefs (never raw ``id()``).

    Returns ``(False, ())`` when a non-``None`` plan cannot be weak-referenced
    (callers skip caching cleanly without leaking or risking ABA collisions).
    """
    if plan is None:
        return None, ()
    if isinstance(plan, tuple):
        refs = []
        live = []
        for p in plan:
            if p is None:
                refs.append(None)
            else:
                try:
                    refs.append(_WeakPlanKey(p))
                except TypeError:
                    return False, ()
                live.append(p)
        return tuple(refs), tuple(live)
    try:
        return _WeakPlanKey(plan), (plan,)
    except TypeError:
        return False, ()


def _register_plan_eviction(live_plans, cache: dict, key) -> None:
    """Attach ``weakref.finalize`` eviction for every live plan object in ``key``."""
    seen: set = set()
    for p in live_plans:
        wk = _WeakPlanKey(p)
        if wk not in seen:
            seen.add(wk)
            weakref.finalize(p, cache.pop, key, None)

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
    plan_tok, live_plans = _plan_weak_token(k_unfold_plan)
    cache_key = None
    if plan_tok is not False:
        cache_key = (_mesh_key(mesh_xy), kgrid, ffi_dial_key(), kconv_backend(mesh_xy, kgrid), n_out,
                     complex_contour, layout, face_shape, right_face_shape,
                     vertex_classes, plan_tok,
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
    if cache_key is not None:
        _chi_minimax_kernel_cache[cache_key] = kernel
        _register_plan_eviction(live_plans, _chi_minimax_kernel_cache, cache_key)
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
    from .subtile_stream import NODES_PER_ACCUMULATE, ROWS_PER_WINDOW, plan_passes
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
                                   chunk_bytes=2 * 16 * int(q_count) * mu * nu, n_nodes=n_nodes,
                                   least_nodes=NODES_PER_ACCUMULATE, least_rows=ROWS_PER_WINDOW)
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

    negate_full_q_np = None
    if ordered:
        coords = np.unravel_index(np.arange(nk), tuple(kgrid))
        negate_full_q_np = np.asarray(
            np.ravel_multi_index(
                tuple((-c) % n for c, n in zip(coords, tuple(kgrid))), tuple(kgrid)
            ),
            dtype=np.int32,
        )

    _nodes_shard = MinimaxNodes(
        t=NamedSharding(mesh_xy, _rep1),
        alpha=NamedSharding(mesh_xy, _rep1 if n_out == 1 else P()),
    )

    def _finish_chi(value):
        value = _chi_fftn_local(value)
        # Physical orientation on the full grid: the finished row q is the
        # transform's row -q (as the retarded stream's ordered finish).
        if negate_full_q_np is not None:
            value = jnp.take(value, jnp.asarray(negate_full_q_np, dtype=jnp.int32), axis=0)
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
        n_rmu=px * R, n_right=n_rmu, ns=ns, mesh=mesh_xy, q_store=False)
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
    peak_bytes: float | None = None
    chunk_cap_bytes: int | None = None


def _chi_direct_chunk_cap_bytes(room_bytes: float | None) -> int:
    """Quantized cap for ``_get_chi_direct_kernel_subtile_2d`` node-chunk buffer: ``<= min(TILE_BYTES, 0.25 * room)``."""
    from lxkit import memory as _mem
    from runtime.tiles import TILE_BYTES
    if room_bytes is None or float(room_bytes) <= 0.0:
        return int(TILE_BYTES)
    raw = min(float(TILE_BYTES), 0.25 * float(room_bytes))
    return int(_mem.snap_pow2_bucket(raw, floor=64 << 20, ceil=int(TILE_BYTES)))


def _chi_row_bytes_for(*, nk: int, nk_in: int, nb_full: int, ns: int,
                       n_out: int, greens: int, nu: int,
                       n_q_out: int | None = None,
                       direct_stream: bool = False,
                       q_store: bool = False) -> int:
    n_kconv = 1 if (direct_stream or q_store) else int(n_out)
    q_eff = int(n_q_out) if (q_store and n_q_out is not None) else int(nk)
    return 16 * (int(greens) * int(nk_in) * int(ns) * int(ns) * int(nu)
                 + 2 * n_kconv * q_eff * int(nu)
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
    n_q_out: int | None = None,
    direct_stream: bool = False,
    q_store: bool = False,
    tile_bytes: float | int | None = None,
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
                greens=greens, nu=s_cols, n_q_out=n_q_out,
                direct_stream=bool(direct_stream), q_store=bool(q_store)),
            cuts_fn,
            tile_bytes=tile_bytes,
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
    direct_stream: bool = False,
    q_store: bool = False,
) -> ChiSubTile2DPlan | None:
    """Choose an automatic 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` plan for ``chi0``.

    Cascade (zero user knobs, strict ``O(1)`` HBM):
      1. If ``1×1`` resident ``"axis"`` (``conj_b=True``) + ``acc0`` + pass tile
         fits ``room``, return ``None`` (existing ``1×1`` ``"axis"``, 0 overhead).
      2. Search ``(N_mu, N_nu)`` with ``1 <= N_nu <= N_mu`` minimizing
         ``N_mu * N_nu`` and preferring balanced grids meeting
         ``min(S_rows, S_cols) * ns >= 128`` (e.g. ``2×2`` over ``4×1``) before
         preferring ``N_nu = 1``, such that
         ``psi_left(S_mu) + psi_right(S_nu) + acc_eff(S_mu, S_nu) + d2h_strip + pass_tile(R(S_nu)) + chunk_buf + scr <= 0.90 * room``,
         where ``acc_eff`` is ``2.0 * acc_sub`` on minimax spill with ``n_out >= 2``
         (tuple return materializes a 2nd copy in XLA GPU), ``1.0 * acc_sub`` on
         direct-stream / single-output spill, and ``acc0 + acc_sub`` when resident.
         Verify actual orbit-aligned partition against ``room``.
      3. If no ``(N_mu, N_nu)`` fits, fall back to ``select_finest_subtile_grid``
         (returning ``None`` for ``"face"`` only when neither axis can split).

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
            n_q_out=int(n_q_out), direct_stream=bool(direct_stream), q_store=bool(q_store),
        )

    platform = str(mesh_platform(mesh_xy)).upper()
    if platform == "CPU":
        return None

    from lxkit import memory as _mem
    ranks = max(1, int(mesh_xy.size))
    _n_faces = 1.0 if (px == py and ns != 4) else 2.0
    F_default = _n_faces * 16.0 * float(nk_in) * float(nb_full) * float(ns) * float(n_rmu) / float(ranks)
    f_b = F_default if F_bytes is None else float(F_bytes)
    b_eff: float | None
    if live_room_bytes is not None:
        # Warm-cache invariant: quantize planning room so allocator jitter never changes compiled sub-tile shapes.
        room = float(_mem.bucket(max(0.0, float(live_room_bytes))))
        b_eff = None if budget_bytes is None else float(budget_bytes)
    elif budget_bytes is not None:
        b_eff = float(budget_bytes)
        room = float(_mem.bucket(max(0.0, b_eff - f_b)))
    else:
        b_eff = float(device_budget_bytes())
        room = float(_mem.bucket(max(0.0, b_eff - f_b)))
    from runtime.tiles import TILE_BYTES as _TILE_BYTES
    headroom_target = None if b_eff is None else max(0.0, 0.84 * b_eff - f_b)
    chunk_cap = _chi_direct_chunk_cap_bytes(room) if bool(direct_stream) else None
    win_tile_bytes = min(int(_TILE_BYTES), max(64 << 20, int(0.25 * room)))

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

    def _direct_chunk_buf(s_nu: int, r_val: int) -> float:
        if not bool(direct_stream):
            return 0.0
        import minimax as _minimax
        from runtime.tiles import tile_units as _tile_units
        cb = 2 * 16 * int(n_q_out) * int(r_val) * int(s_nu)
        ch = max(1, int(_tile_units(cb, int(_minimax.RESPONSE_NODE_CAPACITY), cap_bytes=chunk_cap)))
        return float(ch * cb)

    def _pass_need(s_mu: int, s_nu: int, r_val: int) -> float:
        psi_b = 16.0 * float(nk_in) * float(ns) * float(nb_full) * float(s_mu + s_nu)
        # _get_chi_direct_kernel_subtile_2d returns a single 4D sub_acc (1.0x),
        # whereas _get_chi_minimax_kernel_subtile_2d returns tuple(sub_acc[o] for o in
        # range(n_out)), forcing XLA GPU to materialize a 2nd copy (2.0x acc_sub) when
        # not direct_stream and n_out >= 2. Resident updates hold acc_full + acc_sub.
        acc_sub = 16.0 * float(n_out) * float(n_q_out) * float(s_mu) * float(s_nu)
        acc_b = (
            (2.0 * acc_sub if (not direct_stream and int(n_out) >= 2) else acc_sub)
            if out_host_spill
            else (acc_full + acc_sub)
        )
        # Bounded D2H staging strip on spill: StreamedBank uses <= 64 MiB pieces,
        # write_q_host_subtile slices <= 256 MiB strips (bounded by acc_sub).
        d2h_strip = (
            (min(float(64 << 20), acc_sub) if direct_stream else min(float(256 << 20), acc_sub))
            if out_host_spill
            else 0.0
        )
        rb = _chi_row_bytes_for(
            nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=int(n_out),
            greens=greens, nu=s_nu, n_q_out=int(n_q_out),
            direct_stream=bool(direct_stream), q_store=bool(q_store))
        scr = float(chi0_kconv_scratch(
            kgrid=kgrid_t, n_parent=nk_in, n_rmu=px * int(r_val),
            n_right=py * int(s_nu), ns=ns, mesh=mesh_xy, q_store=bool(q_store)))
        return psi_b + acc_b + d2h_strip + float(r_val) * float(rb) + _direct_chunk_buf(s_nu, r_val) + scr

    rb_1x1 = _chi_row_bytes_for(
        nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=int(n_out),
        greens=greens, nu=local_cols, n_q_out=int(n_q_out),
        direct_stream=bool(direct_stream), q_store=bool(q_store))
    R_1x1, _ = plan_windows(local_rows, rb_1x1, _get_row_cuts)
    psi_1x1 = 16.0 * float(nk_in) * float(ns) * float(nb_full) * float(local_rows + local_cols)
    scr_1x1 = float(chi0_kconv_scratch(
        kgrid=kgrid_t, n_parent=nk_in, n_rmu=px * int(R_1x1),
        n_right=n_rmu, ns=ns, mesh=mesh_xy, q_store=bool(q_store)))
    acc_1x1 = (
        2.0 * acc_full if (out_host_spill and not direct_stream and int(n_out) >= 2) else acc_full
    )
    d2h_1x1 = (
        (min(float(64 << 20), acc_full) if direct_stream else min(float(256 << 20), acc_full))
        if out_host_spill
        else 0.0
    )
    need_1x1 = (
        psi_1x1 + acc_1x1 + d2h_1x1 + float(R_1x1) * float(rb_1x1)
        + _direct_chunk_buf(local_cols, R_1x1) + scr_1x1
    )
    gate_1x1 = 0.90 * room
    if headroom_target is not None:
        # Continuous, monotonically non-increasing 1x1 gate across f_b = 0.84*B:
        # allows genuinely tiny 1x1 problems (<= min(5% B, 25% room)) to stay 1x1
        # even when f_b >= 0.84*B, without any discontinuous upward jump into OOM.
        tiny_1x1_cap = min(0.05 * b_eff, 0.25 * room)
        gate_1x1 = min(gate_1x1, max(headroom_target, tiny_1x1_cap))
    if need_1x1 <= gate_1x1:
        return None

    from .subtile_stream import select_finest_subtile_grid, select_subtile_2d_grid

    row_cuts = _get_row_cuts()
    col_cuts = sorted(orbit_cuts(g_rsrc, py, ns))
    r_cache: dict[int, int] = {}

    def _need_est(est_sm: int, est_sn: int) -> float:
        r_est = r_cache.get(est_sn)
        if r_est is None:
            rb_e = _chi_row_bytes_for(
                nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=int(n_out),
                greens=greens, nu=est_sn, n_q_out=int(n_q_out),
                direct_stream=bool(direct_stream), q_store=bool(q_store))
            r_e, _ = plan_windows(local_rows, rb_e, lambda: row_cuts, tile_bytes=win_tile_bytes)
            r_est = r_cache[est_sn] = int(r_e)
        return _pass_need(est_sm, est_sn, min(int(r_est), int(est_sm)))

    def _build_grid(n_mu: int, n_nu: int):
        return plan_chi_subtile_2d(
            mesh_xy=mesh_xy, kgrid=kgrid_t, k_unfold_plan=k_unfold_plan,
            face_shape=face_shape, n_out=n_out, complex_contour=complex_contour,
            real_times=real_times, target_row_slabs=n_mu, target_col_slabs=n_nu,
            out_host_spill=bool(out_host_spill), row_cuts=row_cuts, col_cuts=col_cuts,
            n_q_out=int(n_q_out), direct_stream=bool(direct_stream), q_store=bool(q_store),
            tile_bytes=win_tile_bytes,
        )

    max_row_slabs = min(32, local_rows, len(row_cuts) + 1)
    max_col_slabs = min(32, local_cols, len(col_cuts) + 1)
    cand = select_subtile_2d_grid(
        local_rows,
        local_cols,
        need_bytes_fn=_need_est,
        room_bytes=room,
        safety=0.90,
        headroom_target_bytes=headroom_target,
        max_slabs=32,
        max_row_slabs=max_row_slabs,
        max_col_slabs=max_col_slabs,
        ns=ns,
        build_fn=_build_grid,
        verify_need_fn=lambda c: _pass_need(c.S_rows, c.S_cols, c.R),
    )
    if cand is None:
        # Line 1353 already returned None when 1x1 fits gate_1x1; never fall back
        # to full 1x1 face OOM when room is exhausted or smaller than the finest split.
        cand = select_finest_subtile_grid(
            local_rows,
            local_cols,
            max_slabs=32,
            max_row_slabs=max_row_slabs,
            max_col_slabs=max_col_slabs,
            ns=ns,
            build_fn=_build_grid,
        )
    if cand is not None:
        from dataclasses import replace as _dc_replace
        cand = _dc_replace(
            cand,
            peak_bytes=float(_pass_need(cand.S_rows, cand.S_cols, cand.R)),
            chunk_cap_bytes=chunk_cap,
        )
    return cand


_CHI_SUBTILE_2D_KERNEL_CACHE: dict = {}
_CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE: dict = {}


@lru_cache(maxsize=32)
def _cached_sharded_c128_zeros_helper(mesh_xy: Mesh, shape: tuple[int, ...], spec: P):
    """Unified cached complex128 sharded-zeros allocator keyed on ``(mesh_xy, shape, spec)``."""
    shape_t = tuple(int(s) for s in shape)
    sharding = NamedSharding(mesh_xy, spec)

    @partial(jax.jit, out_shardings=sharding)
    def _mk_zeros():
        return jnp.zeros(shape_t, dtype=jnp.complex128)

    return _mk_zeros


@lru_cache(maxsize=32)
def _get_chi_subtile_resident_updater_nd(mesh_xy: Mesh, S_rows: int, S_cols: int, ndim: int):
    """Unified rank-local donated updater for 3D ``(nq, mu, nu)`` or 4D ``(no, nq, mu, nu)`` carries."""
    sm, sn, nd = int(S_rows), int(S_cols), int(ndim)
    if nd not in (3, 4):
        raise ValueError(f"_get_chi_subtile_resident_updater_nd: ndim must be 3 or 4, got {nd}")
    lead = nd - 2
    spec = P(*((None,) * lead), "x", "y")

    @partial(jax.jit, donate_argnums=(0,))
    def _upd(acc0, sub, rs, rlo, rhi, cs, clo, chi):
        def _local(a, s, r0, rl, rh, c0, cl, ch):
            lead_shape = tuple(int(a.shape[i]) for i in range(lead))
            zero_lead = (jnp.int32(0),) * lead
            cur = jax.lax.dynamic_slice(a, (*zero_lead, r0, c0), (*lead_shape, sm, sn))
            rmask = (jnp.arange(sm, dtype=jnp.int32) >= rl) & (jnp.arange(sm, dtype=jnp.int32) < rh)
            cmask = (jnp.arange(sn, dtype=jnp.int32) >= cl) & (jnp.arange(sn, dtype=jnp.int32) < ch)
            live = (rmask[:, None] & cmask[None, :]).reshape((1,) * lead + (sm, sn))
            merged = jnp.where(live, s, cur)
            return jax.lax.dynamic_update_slice(a, merged, (*zero_lead, r0, c0))

        return jax.shard_map(
            _local, mesh=mesh_xy,
            in_specs=(spec, spec, P(), P(), P(), P(), P(), P()),
            out_specs=spec, check_vma=False,
        )(acc0, sub, rs, rlo, rhi, cs, clo, chi)

    return _upd


def _get_chi_resident_zeros_fn(mesh_xy: Mesh, n_q_out: int, n_rmu: int):
    """Cached zero-allocator for resident ``(n_q_out, n_rmu, n_rmu)`` ``chi0`` accumulation."""
    return _cached_sharded_c128_zeros_helper(
        mesh_xy, (int(n_q_out), int(n_rmu), int(n_rmu)), P(None, "x", "y"),
    )


def _get_chi_subtile_resident_updater(mesh_xy: Mesh, S_rows: int, S_cols: int):
    """Cached rank-local donated updater copying live ``[rlo:rhi, clo:chi]`` into resident ``acc0``."""
    return _get_chi_subtile_resident_updater_nd(mesh_xy, int(S_rows), int(S_cols), 3)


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
    plan_tok, live_plans = _plan_weak_token(k_unfold_plan)
    key = None
    if plan_tok is not False:
        key = (
            _mesh_key(mesh_xy), kgrid_t, int(n_out), bool(complex_contour), bool(real_times),
            tuple(int(v) for v in face_shape), plan_tok, R, S_rows, S_cols, W_max,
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

        n_live_w = jnp.sum(row_windows[:, 3] > row_windows[:, 2]).astype(jnp.int32)

        def _pass_step(state):
            w_idx, a_sub = state
            row_spec = jax.lax.dynamic_index_in_dim(row_windows, w_idx, axis=0, keepdims=False)
            s_full, s_rel, lo, hi = jax.lax.optimization_barrier(
                (row_spec[0], row_spec[1], row_spec[2], row_spec[3]))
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

            out_sub = jax.shard_map(
                _write_rows, mesh=mesh_xy,
                in_specs=(P(None, None, "x", "y"), P(None, None, "x", "y"), P(), P(), P()),
                out_specs=P(None, None, "x", "y"), check_vma=False,
            )(a_sub, value, s_rel, lo, hi)
            return w_idx + jnp.int32(1), out_sub

        # Padded trailing rows have lo == hi == 0 (SubTile2DGrid); while_loop over the live
        # prefix avoids carrying sub_acc through lax.cond, preserving GPU XLA buffer aliasing.
        _, sub_acc = jax.lax.while_loop(
            lambda st: st[0] < n_live_w, _pass_step, (jnp.zeros((), jnp.int32), sub_acc),
        )
        # Returning an n_out-tuple forces XLA GPU to materialize separate output buffers
        # alongside sub_acc when n_out >= 2 (2.0x acc_sub peak, priced in choose_chi_subtile_2d).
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
    if key is not None:
        _CHI_SUBTILE_2D_KERNEL_CACHE[key] = kernel
        _register_plan_eviction(live_plans, _CHI_SUBTILE_2D_KERNEL_CACHE, key)
    return kernel


def _get_chi_direct_resident_zeros_fn(mesh_xy: Mesh, n_out: int, n_q_out: int, n_rmu: int):
    """Cached zero-allocator for resident 4D ``(n_out, n_q_out, n_rmu, n_rmu)`` direct χ₀."""
    return _cached_sharded_c128_zeros_helper(
        mesh_xy, (int(n_out), int(n_q_out), int(n_rmu), int(n_rmu)), P(None, None, "x", "y"),
    )


def _get_chi_direct_subtile_resident_updater(mesh_xy: Mesh, S_rows: int, S_cols: int):
    """Cached rank-local donated updater copying live 4D ``[rlo:rhi, clo:chi]`` into resident carry."""
    return _get_chi_subtile_resident_updater_nd(mesh_xy, int(S_rows), int(S_cols), 4)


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
    n_cap = int(minimax.RESPONSE_NODE_CAPACITY)
    chunk_bytes = 2 * 16 * len(q_sel) * R * S_cols
    chunk_cap = None if plan_2d.chunk_cap_bytes is None else int(plan_2d.chunk_cap_bytes)
    chunk = max(1, int(tile_units(chunk_bytes, n_cap, cap_bytes=chunk_cap)))
    br_key = None if band_ranges is None else tuple((int(a), int(b)) for a, b in band_ranges)
    plan_ref = weakref.ref(k_unfold_plan)
    key = (
        _mesh_key(mesh_xy), kgrid_t, int(n_out), bool(ordered), bool(node_poly),
        tuple(int(v) for v in face_shape), plan_ref, R, S_rows, S_cols, W_max, int(chunk),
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
        dtype=jnp.complex128, layout="axis",
        enable_active_range=(br_key is not None or use_conj_right), warmup=False,
    )
    pass_active = (
        tuple(g_plan.prepare_active_range(*bounds) for bounds in br_key)
        if (br_key is not None and not use_conj_right) else (None, None)
    )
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

        n_live_w = jnp.sum(row_windows[:, 3] > row_windows[:, 2]).astype(jnp.int32)

        def _pass_step(state):
            w_idx, a_sub = state
            row_spec = jax.lax.dynamic_index_in_dim(row_windows, w_idx, axis=0, keepdims=False)
            s_full, s_rel, lo, hi = jax.lax.optimization_barrier(
                (row_spec[0], row_spec[1], row_spec[2], row_spec[3]),
            )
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
                        band_range=(br_key[int(current)] if (br_key is not None and use_conj_right) else None),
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

            def _chunk_body(st_c):
                c, acc = st_c

                def _one(_, j):
                    n_idx = c * chunk + j
                    return None, jax.lax.cond(n_idx < count, lambda: _node_rows(n_idx), _skipped)

                _, rows = jax.lax.scan(
                    _one,
                    None,
                    jax.lax.optimization_barrier(jnp.arange(chunk, dtype=jnp.int32)),
                    unroll=1,
                )
                w = jax.lax.optimization_barrier(
                    jax.lax.dynamic_slice_in_dim(weights, c * chunk, chunk, axis=2),
                )
                projection = jnp.transpose(w, (2, 0, 1)).reshape(2 * chunk, -1)
                live_terms = (2 * jnp.clip(count - c * chunk, 0, chunk)).astype(jnp.int32)
                plane = rows.reshape((2 * chunk, n_q_out, px * R, py * S_cols))
                acc = _block_add(acc, plane, projection, live_terms)
                return c + 1, acc

            _, out_sub = jax.lax.while_loop(
                lambda st_c: st_c[0] < n_chunks, _chunk_body, (jnp.zeros((), jnp.int32), a_sub),
            )
            return w_idx + jnp.int32(1), out_sub

        # Padded trailing rows have lo == hi == 0 (SubTile2DGrid); while_loop over the live
        # prefix avoids carrying sub_acc through lax.cond, preserving GPU XLA buffer aliasing.
        _, sub_acc = jax.lax.while_loop(
            lambda st: st[0] < n_live_w, _pass_step, (jnp.zeros((), jnp.int32), sub_acc),
        )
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
    plan_tok, live_plans = _plan_weak_token(k_unfold_plan)
    cache_key = None
    if plan_tok is not False:
        cache_key = ("fractional_contour", _mesh_key(mesh_xy), grid, ffi_dial_key(),
                     n_out, layout, face_shape, plan_tok, ordered, left_is_nmu)
        if cache_key in _chi_minimax_kernel_cache:
            return _chi_minimax_kernel_cache[cache_key]

    if face_shape is None:
        raise ValueError(
            "_get_chi_fractional_contour_kernel(layout='face') requires "
            "face_shape=(nk, nb_full, n_rmu, nspinor)")
    kernel = _get_chi_fractional_contour_kernel_face(
        mesh_xy, grid, n_out, face_shape, k_unfold_plan=k_unfold_plan,
        layout=layout, ordered=ordered, left_is_nmu=left_is_nmu)
    if cache_key is not None:
        _chi_minimax_kernel_cache[cache_key] = kernel
        _register_plan_eviction(live_plans, _chi_minimax_kernel_cache, cache_key)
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
        from .greens_function_kernel import uses_device_conj_b as _uses_conj_b
        _direct_conj_right = (sum_layout == "axis" and _uses_conj_b(mesh_xy))
        pass_gemm = gemm_plan(mesh_xy, m=px * subtile.rows * ns, k=nb_full, n=n_rmu * ns,
                              nq=nk_shape, dtype=jnp.complex128, layout=sum_layout,
                              enable_active_range=(band_ranges is not None or _direct_conj_right),
                              warmup=False)
        pass_active = (tuple(pass_gemm.prepare_active_range(*bounds) for bounds in band_ranges)
                       if band_ranges is not None and sum_layout == "axis" and not _direct_conj_right
                       else (None, None))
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
                    gather_q_arr = jnp.asarray(gather_q, dtype=jnp.int32)
                    reverse_q_arr = jnp.asarray(reverse_q, dtype=jnp.int32)

                    def _fft_one_channel(_, acc_c):
                        # One channel plane's transform is live at a time.
                        acc_c = jax.lax.optimization_barrier(acc_c)
                        value = chi_fftn(acc_c)
                        return None, jnp.stack((
                            jnp.conj(jnp.take(value, gather_q_arr, axis=0)),
                            jnp.take(value, reverse_q_arr, axis=0),
                        ))

                    def _eval_orientation(lw, lt, lref, uw, ut, uref):
                        lw, uw = jax.lax.optimization_barrier((lw, uw))
                        acc = jax.lax.with_sharding_constraint(
                            jnp.zeros((len(keys), nk, px * rows_w, right_extent), jnp.complex128),
                            selected_shard)
                        acc = photon_planes(acc, pair, loads, live, parent, lw, uw, lt, lref,
                                            ut, uref)
                        _, ch_planes = jax.lax.scan(_fft_one_channel, None, acc, unroll=1)
                        return ch_planes

                    orient_list = orientations(time, *band)
                    if len(orient_list) == 1:
                        stacked = _eval_orientation(*orient_list[0])
                    else:
                        xs_orient = jax.lax.optimization_barrier(tuple(
                            jnp.stack([jnp.asarray(item[k]) for item in orient_list])
                            for k in range(6)
                        ))

                        def _orient_step(_, o_xs):
                            o_xs = jax.lax.optimization_barrier(o_xs)
                            return None, _eval_orientation(*o_xs)

                        _, by_orient = jax.lax.scan(_orient_step, None, xs_orient, unroll=1)
                        stacked = jnp.swapaxes(by_orient, 0, 1).reshape(
                            (len(keys), 2 * len(orient_list), len(gather_q), px * rows_w, right_extent)
                        )
                    return jax.lax.with_sharding_constraint(stacked, plane_shard)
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
            from .greens_function_kernel import green_right_operand, merge_spin_centroid, uses_device_conj_b
            from .subtile_stream import (band_complete, stream_passes, window_load,
                                         window_mun_rows_from_nmu, window_rows)
            rows_all, cols_all = (
                band_complete(psi_mun, psi_nmu, mesh_xy, input_layout=layout, left_is_nmu=left_is_nmu)
                if sum_layout == "axis" else (psi_mun, psi_nmu)
            )
            use_conj_right = (sum_layout == "axis" and uses_device_conj_b(mesh_xy))
            # In axis layout borrow cols_all with device conj_b on load when supported
            # (zero +F/P copy), else pre-form the conjugated right operand once; in face
            # layout borrow cols_all directly via panel_matmul's face_raw_b+conj_b path.
            right = (
                merge_spin_centroid(cols_all, 2, 3) if use_conj_right
                else (green_right_operand(cols_all) if sum_layout == "axis" else None)
            )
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
                                           if (band_ranges is not None and (sum_layout == "face" or use_conj_right))
                                           else None),
                                       real_weights=False, right=right,
                                       conj_right=use_conj_right,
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


def _place_on_carrier(arr, carrier_ref, *, cached: bool = True):
    """Place a small host control array replicated on ``carrier_ref``'s mesh (0 XLA compiles)."""
    sh = getattr(carrier_ref, "sharding", None)
    if isinstance(sh, NamedSharding):
        rep = NamedSharding(sh.mesh, P())
        return (device_put_process_local_cached(arr, rep) if cached
                else device_put_process_local(arr, rep))
    return jnp.asarray(arr)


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

        unocc_sched = jax.lax.optimization_barrier(jnp.arange(nt_unocc, dtype=jnp.int32))
        acc_out, _ = jax.lax.scan(_inner, acc, unocc_sched, unroll=1)
        return acc_out, None

    occ_sched = jax.lax.optimization_barrier(jnp.arange(nt_occ, dtype=jnp.int32))
    chi_qz, _ = jax.lax.scan(_outer, zero, occ_sched, unroll=1)
    return jnp.swapaxes(chi_qz, 0, 1) / jnp.sqrt(jnp.asarray(nk, jnp.float64))


_PARENT_UNFOLD_OPERANDS: dict = {}


def _parent_face_unfold_operands(plan, mesh_xy):
    """Place the eight typed parent-unfold tables from host data on their declared mesh axes."""
    plan_tok, live_plans = _plan_weak_token(plan)
    key = None if plan_tok is False else (plan_tok, _mesh_key(mesh_xy))
    if key is not None:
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
    if key is not None:
        _PARENT_UNFOLD_OPERANDS[key] = hit
        _register_plan_eviction(live_plans, _PARENT_UNFOLD_OPERANDS, key)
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
    plan_tok, live_plans = _plan_weak_token(k_unfold_plan)
    key = None
    if plan_tok is not False:
        key = ("direct_fractional_q_face", _mesh_key(mesh_xy), int(nb_full),
               int(occ_lo), int(occ_hi), int(unocc_lo), int(unocc_hi),
               tile, int(n_z), int(n_q), plan_tok, layout, ordered, left_is_nmu)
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

    from distrib_la import cuda_lhs_jit
    in_specs = (PSI_NMU_SPEC if left_is_nmu else PSI_MUN_SPEC, PSI_NMU_SPEC,
                P(None, None), P(None, None),
                P(None, None), P(None)) + (() if k_unfold_plan is None else _PARENT_UNFOLD_SPECS)
    out_spec = P(None, None, "x", "y")
    kernel = cuda_lhs_jit(
        mesh_xy,
        shard_map(
            _local, mesh=mesh_xy, in_specs=in_specs,
            out_specs=out_spec, check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, out_spec),
    )
    if key is not None:
        _chi_minimax_kernel_cache[key] = kernel
        _register_plan_eviction(live_plans, _chi_minimax_kernel_cache, key)
    return kernel


def _cached_sharded_c128_zeros_program(mesh_xy: Mesh, zshape: tuple[int, ...], is_4d: bool):
    """Cached zero-array producer for empty-occupation fractional-contour early exit."""
    zspec = P(None, None, "x", "y") if is_4d else P(None, "x", "y")
    return _cached_sharded_c128_zeros_helper(mesh_xy, tuple(int(s) for s in zshape), zspec)


_cached_sharded_c128_zeros_program.cache_clear = _cached_sharded_c128_zeros_helper.cache_clear
_cached_sharded_c128_zeros_program.cache_info = _cached_sharded_c128_zeros_helper.cache_info
