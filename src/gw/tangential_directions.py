"""Direction selection and the per-parent state panels the pencil consumes.

Line, imaginary and infinity supports (W 14), the ordered partner
directions and their dedupe (W 29), and the model diagnostics evaluated
against the bank moments. A line support's directions depend on its own
sample only, so the producer selects them and stores the states
(``line_sample_states``, ``line_panels``); the constructor reads them back
(``line_panel_states``) and selects the dense on-axis supports itself
(``select_round_states``). Both use the same state equations.
"""

from __future__ import annotations

import math
from functools import lru_cache, partial, wraps

import distrib_la
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from lxkit import to_transpose_partner

from common.collectives import device_put_process_local_cached, ordered_psum
from common.device_index import device_index
from common.host_spill import safe_delete, safe_delete_owned
from common.log import get_logger
from common.q_store import pad_q_array, slice_q_span

log = get_logger(__name__)


def device_points(mesh_xy, points):
    """Place complex frequency coordinates as replicated data on the mesh."""
    return device_put_process_local_cached(np.asarray(points, np.complex128), NamedSharding(mesh_xy, P()))


def _complex_point(value):
    return complex(value["real"], value["imag"]) if isinstance(value, dict) else complex(value)


def sample_points(mesh_xy, recipe):
    """Map each finite sample ID to its physical frequency, including repeated roles."""
    ids = np.asarray(recipe["distinct_id"], np.int64)
    active = ids >= 0
    finite_ids = ids[active]
    values = np.asarray([_complex_point(z) for z in recipe["z_ry"]], np.complex128)[active]
    points = np.zeros(finite_ids.max(initial=-1) + 1, np.complex128)
    points[finite_ids] = values
    if not np.all(points[finite_ids] == values):
        raise ValueError(_SAMPLE_ID_ERROR)
    return device_points(mesh_xy, points)


def _node_scale(zs, jz, scale):
    """A state's derivative scale from the sample point ``zs[jz]`` (traced): ``scale`` is ``None``
    (1, the time-reversal route) or ``(factor, conjugate)``: factor * (conj z if conjugate else z).
    The products are exact (a factor of +-2), so the value is the host's ``np.complex128`` bit
    for bit."""
    if scale is None:
        return jnp.asarray(1.0, jnp.complex128)
    factor, conjugate = scale
    z = jax.lax.dynamic_index_in_dim(zs, jz, axis=0, keepdims=False)
    return factor * (jnp.conj(z) if conjugate else z)


_SAMPLE_ID_ERROR = ("GATE tangential_sample_identity: got: absent/inconsistent point; "
                    "want: one z per distinct_id; why: roles share bank evaluations only")


def _sample_point(recipe, sample_id):
    """Read a deduplicated physical point from the canonical role arrays."""
    rows = np.flatnonzero(np.asarray(recipe["distinct_id"]) == sample_id)
    if not len(rows):
        raise ValueError(_SAMPLE_ID_ERROR)
    points = recipe["z_ry"]
    z = _complex_point(points[rows[0]])
    if not all(_complex_point(points[i]) == z for i in rows):
        raise ValueError(_SAMPLE_ID_ERROR)
    return z


def _normalize_symmetric_complex_mask(
    symmetric_complex,
    n_parents: int,
    *,
    ordered: bool = False,
    real: int | None = None,
) -> np.ndarray:
    """Normalize scalar or per-parent ``symmetric_complex`` flag into ``bool[n_parents]``.

    Never calls ``bool()`` on multi-element arrays or sequences; enforces ``False``
    for ``ordered=True`` and for padded synthetic rows ``>= real``.
    """
    n_p = max(0, int(n_parents))
    n_real = n_p if real is None else min(n_p, max(0, int(real)))
    if ordered or n_p == 0:
        return np.zeros((n_p,), dtype=bool)
    if isinstance(symmetric_complex, (tuple, list, np.ndarray)):
        arr = np.asarray(symmetric_complex, dtype=bool)
        if arr.ndim == 0:
            out = np.full((n_p,), bool(arr.item()), dtype=bool)
        else:
            if arr.ndim != 1:
                raise ValueError(
                    f"GATE tangential_symmetric_complex: got shape {arr.shape}; "
                    "want: scalar bool or 1D per-parent mask"
                )
            if arr.size < n_real or arr.size > n_p:
                raise ValueError(
                    f"GATE tangential_symmetric_complex: got mask length {arr.size}; "
                    f"want: between real={n_real} and batch={n_p}"
                )
            out = np.zeros((n_p,), dtype=bool)
            out[:arr.size] = arr
    else:
        out = np.full((n_p,), bool(symmetric_complex), dtype=bool)
    if n_real < n_p:
        out[n_real:] = False
    return out


@lru_cache(maxsize=None)
def _round_kernels(mesh, layout="batch"):
    """Selection programs for batch or whole-mesh face stacks of parents.

    Batch arrays carry their parent axis over ('x','y'). Face arrays carry
    their parents on an unsharded leading axis at P(None,'x','y'). Scalars
    are replicated.
    """
    from types import SimpleNamespace
    from jax import shard_map

    from gw.tangential_execution import face_program, face_matmul
    from gw.tangential_local import _mm as _local_product
    batch, rep = P(('x', 'y')), P()
    rep_sh = NamedSharding(mesh, rep)
    mm = face_matmul(mesh) if layout == 'face' else lambda a, b, **kw: _local_product(a, b, **kw)
    adjoint = lambda a: jnp.conj(jnp.swapaxes(a, -1, -2))

    def program(fn, specs, out):
        if layout == 'face':
            return face_program(fn, mesh)
        return jax.jit(shard_map(fn, mesh=mesh, in_specs=specs, out_specs=out, check_vma=False))

    def sample(stack, j):
        # A 3-D stack is one sample with its axis dropped (a line sample): taken as is, no copy.
        return stack if stack.ndim == 3 else jax.lax.dynamic_index_in_dim(stack, j, axis=1, keepdims=False)

    def _take_samples(w, idx):
        return jnp.take(w, idx, axis=1)

    _take = program(_take_samples, (batch, rep), batch)

    def take(indices):
        idx_np = np.asarray(indices, np.int32)
        return lambda w: _take(w, device_put_process_local_cached(idx_np, rep_sh))

    def _act_body(w, dw, j, x, zs, jz, do_conj, use_z, scale_conj, factor):
        # Output and action of state x at sample j: W x, dW x (adjoints when do_conj);
        # conjugate and derivative scale are runtime traced args so all 4 ordered
        # (conjugate, +-2 z / conj z) combinations share ONE compiled GEMM per width.
        # Both batch and face matmul support transa="C" directly (zero full-matrix
        # distributed transpose copy when do_conj=False or True).
        a, d = sample(w, j), sample(dw, j)
        out, act_raw = jax.lax.cond(
            do_conj,
            lambda a, d, x: (mm(a, x, transa="C"), mm(d, x, transa="C")),
            lambda a, d, x: (mm(a, x), mm(d, x)),
            a, d, x,
        )
        z = jax.lax.dynamic_index_in_dim(zs, jz, axis=0, keepdims=False)
        z = jnp.where(scale_conj, jnp.conj(z), z)
        if not jnp.iscomplexobj(act_raw):
            s = jnp.where(use_z, factor * jnp.real(z), jnp.asarray(1.0, act_raw.dtype))
            return out, act_raw * s.astype(act_raw.dtype)
        s = jnp.where(use_z, factor * z, jnp.asarray(1.0, jnp.complex128))
        return out, act_raw * s

    _act = program(_act_body, (batch, batch, rep, batch, rep, rep, rep, rep, rep, rep), (batch, batch))

    def act(conjugate, scale=None):
        do_conj_np = np.bool_(bool(conjugate))
        use_z_np = np.bool_(scale is not None)
        factor_np = np.float64(0.0 if scale is None else scale[0])
        scale_conj_np = np.bool_(False if scale is None else bool(scale[1]))
        return lambda w, dw, j, x, zs, jz: _act(
            w, dw, j, x, zs, jz,
            device_put_process_local_cached(do_conj_np, rep_sh),
            device_put_process_local_cached(use_z_np, rep_sh),
            device_put_process_local_cached(scale_conj_np, rep_sh),
            device_put_process_local_cached(factor_np, rep_sh),
        )

    @lru_cache(maxsize=None)
    def act_pair(ordered):
        """Fused forward + conjugate-output state actions reading W and dW once."""
        s0 = (2, False) if ordered else None
        s1 = (2, True) if ordered else None

        def _act_pair_body(w, dw, j, x, zs, jz):
            a, d = sample(w, j), sample(dw, j)
            o0 = mm(a, x)
            a0 = mm(d, x) * _node_scale(zs, jz, s0)
            o1 = mm(a, o0, transa="C")
            a1 = mm(d, o0, transa="C") * _node_scale(zs, jz, s1)
            return o0, a0, o1, a1
        return program(_act_pair_body, (batch, batch, rep, batch, rep, rep), (batch,) * 4)

    @lru_cache(maxsize=None)
    def act_pair_sym():
        """Fused TRS-even TRIM complex-symmetric line state actions (2 GEMMs instead of 4).

        For complex-symmetric ``W(s)^T = W(s)`` with ``W(s*) = W(s)*``, taking
        ``Q(s*) = conj(Q(s))`` yields ``O(s*) = conj(O(s))`` and ``D(s*) = conj(D(s))``
        identically without evaluating the adjoint GEMMs.
        """
        def _act_pair_sym_body(w, dw, j, x):
            a, d = sample(w, j), sample(dw, j)
            o0 = mm(a, x)
            a0 = mm(d, x)
            return o0, a0, jnp.conj(x), jnp.conj(o0), jnp.conj(a0)
        return program(_act_pair_sym_body, (batch, batch, rep, batch), (batch,) * 5)

    @lru_cache(maxsize=None)
    def act_pair_masked():
        """Per-parent masked TRS-even line actions: ``conj_q`` where ``mask`` else ``output``."""
        def _act_pair_masked_body(w, dw, j, x, mask):
            a, d = sample(w, j), sample(dw, j)
            o0 = mm(a, x)
            a0 = mm(d, x)
            o1_out = mm(a, o0, transa="C")
            a1_out = mm(d, o0, transa="C")
            q1 = jnp.where(mask, jnp.conj(x), o0)
            o1 = jnp.where(mask, jnp.conj(o0), o1_out)
            a1 = jnp.where(mask, jnp.conj(a0), a1_out)
            return o0, a0, q1, o1, a1
        mask_spec = rep if layout == "face" else batch
        return program(_act_pair_masked_body, (batch, batch, rep, batch, mask_spec), (batch,) * 5)

    if layout == "face":
        _px_k, _py_k = int(mesh.shape["x"]), int(mesh.shape["y"])
        _sym_face_map = shard_map(
            lambda a_loc, d_loc: (
                _rsvd_face_complex_sym_local(a_loc, px=_px_k, py=_py_k)
                & _rsvd_face_complex_sym_local(d_loc, px=_px_k, py=_py_k)
            ),
            mesh=mesh, in_specs=(P(None, "x", "y"), P(None, "x", "y")),
            out_specs=P(), check_vma=False,
        )

        def _pair_sym_ok_face(w, dw, j):
            return _sym_face_map(sample(w, j), sample(dw, j))

        pair_sym_ok = face_program(_pair_sym_ok_face, mesh, outputs="scalars")
    else:
        def _pair_sym_ok_batch(w, dw, j):
            a, d = sample(w, j), sample(dw, j)

            def _sym_one(m):
                m_t = jnp.swapaxes(m, -1, -2)
                fin = jnp.all(jnp.isfinite(m), axis=(-2, -1))
                scale = jnp.max(jnp.abs(m), axis=(-2, -1))
                diff = jnp.max(jnp.abs(m - m_t), axis=(-2, -1))
                return (
                    fin & jnp.isfinite(scale) & jnp.isfinite(diff)
                    & (diff <= 1.0e-10 * jnp.maximum(scale, 1.0e-30))
                )

            ok_loc = _sym_one(a) & _sym_one(d)
            return jax.lax.all_gather(ok_loc, ("x", "y"), axis=0, tiled=True)

        pair_sym_ok = jax.jit(
            shard_map(
                _pair_sym_ok_batch, mesh=mesh,
                in_specs=(batch, batch, rep), out_specs=rep, check_vma=False,
            ),
            out_shardings=rep_sh,
        )

    @lru_cache(maxsize=None)
    def minus_q_partner(flags):
        """Act with the stored minus-q partner W_q(-conj z) on this parent's original directions.

        The original state at z needs the adjoint to reach -z. Its conjugate
        state at conj z needs the stored value directly at -conj z. Each
        derivative is with respect to s at -conj z; ``scales`` converts it to
        the derivative with respect to z there.
        """
        def _minus_q_partner_body(w, dw, xs, j, zs, jz):
            a, d = sample(w, j), sample(dw, j)
            outputs = []
            for k, conjugate in enumerate(flags):
                ta = "N" if conjugate else "C"
                # dW/dz at the mirror node -node: -2 node, node = conj z (conjugate state) or z.
                outputs.extend((
                    mm(a, xs[:, k], transa=ta),
                    mm(d, xs[:, k], transa=ta) * _node_scale(zs, jz, (-2, conjugate)),
                ))
            return tuple(outputs)
        return program(_minus_q_partner_body, (batch, batch, batch, rep, rep, rep),
                       (batch,) * (2 * len(flags)))

    def dedupe(q, o):
        # O W-output of the direction set Q: the part of O outside span(Q), and O O^H for its scale.
        rest = o - mm(q, mm(q,o,transa="C"))
        herm = lambda a: (a + adjoint(a)) / 2
        return herm(mm(o,o,transb="C")), herm(mm(rest,rest,transb="C"))

    def _select_column(q, e):
        return jax.lax.dynamic_index_in_dim(q, e, axis=1, keepdims=False)

    column = program(_select_column, (batch, rep), batch)

    @lru_cache(maxsize=None)
    def columns(count):
        # Every field of a stored panel stack [.., F, n, r] in one program, not one call per field.
        def split_cols(q):
            return tuple(q[:, i] for i in range(count))
        return program(split_cols, (batch,), (batch,) * count)

    @lru_cache(maxsize=None)
    def interleave(count):
        # ``count`` stacks [P, ..] -> [P * count, ..], slot-major (row s * count + e): each rank
        # stacks its own slots' rows, so a batch-layout eigh sees all of them at once.
        def _interleave(*a):
            return jnp.stack(a, axis=1).reshape((-1,) + a[0].shape[1:])
        return program(_interleave, (batch,) * count, batch)

    @lru_cache(maxsize=None)
    def deinterleave(count):
        # The inverse of ``interleave(count)``: [P * count, ..] -> ``count`` stacks [P, ..].
        def split(a):
            a = a.reshape((-1, count) + a.shape[1:])
            return tuple(a[:, e] for e in range(count))
        return program(split, (batch,), (batch,) * count)

    def _apply(m, q):
        return mm(m, q)

    def _signed_herm_body(a, sign):
        return sign * (a + adjoint(a)) / 2

    _signed_herm = program(_signed_herm_body, (batch, rep), batch)
    _pos1_np = np.float64(1.0)
    _neg1_np = np.float64(-1.0)

    def _stack_axis1(*a):
        return jnp.stack(a, axis=1)

    return SimpleNamespace(
        take=take, column=column, columns=columns,
        negative_hermitian=lambda a: _signed_herm(a, device_put_process_local_cached(_neg1_np, rep_sh)),
        hermitian=lambda a: _signed_herm(a, device_put_process_local_cached(_pos1_np, rep_sh)),
        interleave=interleave, deinterleave=deinterleave,
        minus_q_partner=minus_q_partner, act=act, act_pair=act_pair, act_pair_sym=act_pair_sym,
        act_pair_masked=act_pair_masked, pair_sym_ok=pair_sym_ok,
        mesh=mesh, layout=layout,
        apply=program(_apply, (batch, batch), batch),
        stack=program(_stack_axis1, batch, batch),
        dedupe=program(dedupe, (batch, batch), (batch, batch)))


def _port_rung(width: int) -> int:
    """Coarse tangential port rung prior to mesh-divisibility alignment.

    - ``n <= 0``: ``0`` (inert empty panel)
    - ``1 <= n <= 128``: powers of 2 (``4, 8, 16, 32, 64, 128``), matching
      ``tangential_local._pack_bucket_width`` to eliminate ``jit_pad_cols``
      compiles and collapse selection/dedupe/round-kernel cardinality.
    - ``128 < n < 1024``: 2 rungs/octave (``192, 256, 384, 512, 768, 1024``).
    - ``n >= 1024``: ``runtime.padding.ladder_extent(n)`` (8 rungs/octave).
    """
    n = int(width)
    if n <= 0:
        return 0
    if n <= 128:
        return 4 if n <= 4 else (1 << (n - 1).bit_length())
    if n < 1024:
        from runtime.padding import round_up
        return round_up(n, 1 << (n.bit_length() - 2))
    from runtime.padding import ladder_extent
    return ladder_extent(n)


def port_extent(mesh_xy):
    """Direction carrier of a retained width: coarse tangential rungs, tiling the mesh.

    Direction ranks move between rounds, samples and maps; their carriers sit on
    coarse power-of-2 / 2-per-octave rungs below 1024 (and
    ``runtime.padding.ladder_extent`` at ``>= 1024``) so selection and round
    programs repeat without per-multiplet recompilation. No rank cap: the same
    function sizes round sums and pole budgets, which exceed n.
    """
    from runtime.padding import padded_axis
    return lambda width: padded_axis(_port_rung(width), mesh_xy, name="tangential_port",
                                     specs=((P("x", "y"), 0), (P("x", "y"), 1))).carrier


def one_round_extent(counts, infinity_width, mesh_xy):
    """``(column_extent, min_extent)`` of ``round_tables`` for a pencil no other round or SC map repeats.

    The rungs of :func:`port_extent`, which let rounds share programs, made 60928 columns of 52423
    directions at 28368 points: 35 % more memory in every R x R matrix. Here a state is rounded to the
    mesh only, and the whole side to per-rank tiles of 256, the eigensolver's block (less below 2048).
    """
    from runtime.padding import round_up
    divisor = math.lcm(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))

    def tiles(width):
        return -(-int(width) // divisor)
    infinity = tiles(infinity_width)
    side = infinity + max(sum(tiles(c) for c in row) for row in np.asarray(counts))
    block = min(256, 1 << max(0, side.bit_length() - 4))
    return lambda width: divisor * tiles(width), divisor * (round_up(side, block) - infinity)


def line_width_bounds(meta, *, mesh_xy, photon_bases=None):
    """Admission width of each family's line panels: the carrier of its line cap.

    The recipe's cap (ceil(n/16) in production; the family's logical rows when
    the tier sets none) on the extent ladder, the constructor's own bound for a
    line support; a multiplet closed past the cap stores its actual width.
    """
    from gw.tangential_sectors import sector_recipe
    extent = port_extent(mesh_xy)
    recipe = meta.tangential_recipe
    if photon_bases is None:
        families = {"charge": int(meta.n_rmu)}
    else:
        families = {name: (3 if f else 1) * int(b.n_logical)
                    for f, (name, b) in enumerate(zip(("C", "T"), photon_bases))}
    widths = {}
    for name, n in families.items():
        cap = (recipe if photon_bases is None else sector_recipe(recipe, n)).get("line_direction_cap")
        widths[name] = int(extent(max(1, n if cap is None else min(int(cap), n))))
    return widths


def _close_hermitian_cut(row, count, multiplet_tol):
    """Expand ``count`` over any degenerate boundary multiplet (matches distrib_la.polar)."""
    n = len(row)
    while 0 < count < n:
        a, b = float(row[count - 1]), float(row[count])
        if abs(a - b) > multiplet_tol * max(abs(a), abs(b)):
            break
        count += 1
    return count


def _subspace_bucket(n: int, max_w: int) -> tuple[int, int] | None:
    """Return ``(cert_width, ell)`` without inflating ``cert_w`` or ``ell`` past native bounds.

    Inflating ``cert_w`` to a coarse ``n // 4`` rung forced extra subspace
    iterations and cubic ``ell^3`` eigh work on ROCm (+9.9 s on Si 4^3).
    Keeping ``cert_w = max_w`` and ``ell = max_w + max(32, max_w // 2)``
    preserves exact native subspace iteration cost while still unifying all
    ``(B, S, n, n)`` batch shapes and dynamic ``herm_sign`` values onto one
    canonical ``(P, n, n)`` executable per ``(n, cert_w, ell)``.
    """
    n, max_w = int(n), int(max_w)
    if n < _SUBSPACE_EIGH_MIN_N or max_w < 1 or max_w > n:
        return None
    ell = max_w + max(32, max_w // 2)
    if ell >= n // 2 or ell <= max_w:
        return None
    return int(max_w), int(ell)


@lru_cache(maxsize=32)
def _leading_subspace_batch_kernel(
    mesh, n: int, max_width: int, ell: int, rcond: float, multiplet_tol: float,
):
    """Canonical ``(P, n, n)`` rank-local block subspace iteration with dynamic ``herm_sign``."""
    from jax import shard_map
    py = int(mesh.shape["y"])
    batch = P(("x", "y"), None, None)
    rep = NamedSharding(mesh, P())
    out_v = NamedSharding(mesh, batch)

    def _local(a_loc, real_rows, herm_sign):
        local_b = int(a_loc.shape[0])
        r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
        live = (r * local_b + jnp.arange(local_b)) < real_rows
        a = jnp.where(live[:, None, None], a_loc, 0.0)
        a_herm = (0.5 * herm_sign) * (a + jnp.conj(jnp.swapaxes(a, -1, -2)))
        a = jnp.where(herm_sign != 0.0, a_herm, a)
        lam_loc, v_loc, ok_loc = distrib_la.batched_hermitian_subspace_eigh(
            a,
            max_width,
            oversample=ell - max_width,
            rcond=rcond,
            multiplet_tol=multiplet_tol,
            active_mask=live,
            fallback_to_eigh=False,
            return_subspace=True,
            return_converged=True,
        )
        v_fin = jnp.all(jnp.isfinite(lam_loc), axis=-1) & jnp.all(jnp.isfinite(v_loc), axis=(-2, -1))
        ok_loc = ok_loc & ((~live) | v_fin)
        lam_loc = jnp.where(live[:, None], jnp.where(v_fin[:, None], lam_loc, jnp.nan), 0.0)
        v_loc = jnp.where(live[:, None, None], v_loc, 0.0)
        lam_all = jax.lax.all_gather(lam_loc, ("x", "y"), axis=0, tiled=True)
        ok_all = jax.lax.all_gather(ok_loc, ("x", "y"), axis=0, tiled=True)
        return lam_all, v_loc, ok_all

    mapped = shard_map(
        _local, mesh=mesh, in_specs=(batch, P(), P()), out_specs=(P(), batch, P()),
        check_vma=False,
    )
    return jax.jit(mapped, out_shardings=(rep, out_v, rep))


_SUBSPACE_EIGH_MIN_N = 1024
_SUBSPACE_FACE_BATCH_MIN_N = 4096
_SUBSPACE_FACE_SEED = 20261204
_SUBSPACE_FACE_MAX_ELL = 4608
_SUBSPACE_FACE_INIT_STEPS = 4
_SUBSPACE_FACE_STRIDE = 3
_SUBSPACE_FACE_MAX_ROUNDS = 16
_SUBSPACE_FACE_TOL = 1e-12
_PRECOMPILED_AHEAD: dict = {}


def _resolve_rep_eigh_room(
    room_bytes: float | None = None,
    *,
    use_live_room: bool = True,
) -> float | None:
    """Return effective per-rank room in bytes for replicated-eigh gates, or ``None`` if unknown.

    Live room probes (and ``>= 1 GiB`` caller-supplied room values) are quantized via
    ``lxkit.memory.bucket`` / ``room_or_none(bucketed=True)`` so sub-GiB allocator jitter
    never flips compiled-kernel routing across iterations.
    """
    if room_bytes is not None:
        if type(room_bytes).__name__ == "RoomExhausted":
            return 0.0
        try:
            val = float(room_bytes)
        except (TypeError, ValueError):
            val = float("nan")
        if math.isfinite(val) and val >= 0.0:
            if val >= float(1 << 30):
                try:
                    from lxkit import memory as _lx_mem
                    return float(_lx_mem.bucket(int(val)))
                except (ImportError, RuntimeError, ValueError, TypeError):
                    pass
            return val
    if use_live_room:
        try:
            from lxkit import memory as _lx_mem
            live = _lx_mem.room_or_none(bucketed=True)
        except (ImportError, RuntimeError, ValueError, TypeError):
            live = None
        if live is not None:
            return max(0.0, float(live))
    try:
        from common.gpu_utils import device_budget_bytes
        bud = float(device_budget_bytes())
    except (ImportError, RuntimeError, ValueError, TypeError):
        bud = 0.0
    return (0.5 * bud) if bud > 0.0 else None


def _solve_eigh_r0_bcast(g, px: int, py: int):
    """Run ``checked_local_eigh`` on rank ``(0, 0)`` only and broadcast across ``('x', 'y')``.

    Guarding ``checked_local_eigh`` with ``lax.cond(is_r0, ...)`` before the
    ``psum`` broadcast ensures the other ``P - 1`` ranks execute zero eigensolves
    and allocate zero ``cusolverDn``/``rocsolver`` scratch workspace.
    """
    if px * py == 1:
        return distrib_la.checked_local_eigh(g)
    is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
    w, v = jax.lax.cond(
        is_r0,
        distrib_la.checked_local_eigh,
        lambda x: (
            jnp.zeros(x.shape[:-1], dtype=x.real.dtype),
            jnp.zeros_like(x),
        ),
        g,
    )
    w_b = jax.lax.psum(w, ("x", "y"))  # exact-reduce: rank-(0,0) eigh broadcast
    v_b = jax.lax.psum(v, ("x", "y"))  # exact-reduce: rank-(0,0) eigh broadcast
    return w_b, v_b


def _rsvd_face_probe_local(ref, *, m_loc: int, k_loc: int, seed: int, dtype=jnp.complex128):
    """Per-rank deterministic real Gaussian probe tile cast to ``dtype`` (zero replicated probe)."""
    b = int(ref.shape[0])
    ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
    tile_key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), ix), iy)
    tile = jax.random.normal(tile_key, (m_loc, k_loc), dtype=jnp.float64).astype(dtype)
    return jnp.broadcast_to(tile[None], (b, m_loc, k_loc))


def _rsvd_face_tile_small(mat_rep, *, rl: int, cl: int):
    """Slice local ``(rl, cl)`` face tile from a replicated small matrix."""
    ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
    return jax.lax.dynamic_slice(mat_rep, (jnp.int32(0), ix * rl, iy * cl), (mat_rep.shape[0], rl, cl))


def _rsvd_face_gather_small(mat_face, *, ell: int):
    """Gather a small ``(b, ell, ell)`` face matrix via leading-axis ``all_gather`` (Rule 5.2B)."""
    gx = jax.lax.all_gather(mat_face, "x", axis=0)
    gxy = jax.lax.all_gather(gx, "y", axis=0)
    return jnp.transpose(gxy, (2, 1, 3, 0, 4)).reshape((mat_face.shape[0], ell, ell))


def _rsvd_face_col_norms(mat_face):
    """Column 2-norms ``(b, ell)`` of a ``P(None, 'x', 'y')`` face panel."""
    sq_loc = jnp.sum(jnp.real(mat_face * jnp.conj(mat_face)), axis=-2)
    sq_x = ordered_psum(sq_loc, "x")
    return jnp.sqrt(jax.lax.all_gather(sq_x, "y", axis=sq_x.ndim - 1, tiled=True))


def _rsvd_face_scale_cols(v_face, s_rep):
    """Scale columns of a ``P(None, 'x', 'y')`` face panel by a replicated ``(b, ell)`` vector."""
    k_loc = int(v_face.shape[-1])
    s_loc = jax.lax.dynamic_slice_in_dim(s_rep, jax.lax.axis_index("y") * k_loc, k_loc, axis=-1)
    return v_face * s_loc[:, None, :]


def _rsvd_face_finite_local(loc):
    """Per-row global finiteness predicate of a ``P(None, 'x', 'y')`` face tile."""
    return jax.lax.pmin(
        jnp.all(jnp.isfinite(loc), axis=(-2, -1)).astype(jnp.int32), ("x", "y"),
    ).astype(jnp.bool_)


def _rsvd_agree_bool_fn(mesh, *, any_rank: bool = False):
    """Build a ``shard_map`` collective boolean agreement (``pmin`` or ``pmax``) over ``('x', 'y')``."""
    from jax import shard_map
    op = jax.lax.pmax if any_rank else jax.lax.pmin
    return shard_map(
        lambda c: op(c.astype(jnp.int32), ("x", "y")).astype(jnp.bool_),
        mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False,
    )


def _rsvd_face_complex_sym_local(w_loc, *, px: int, py: int, tol: float = 1.0e-10):
    """Per-row exact complex-symmetry predicate ``max|W - W^T| <= tol * max|W|`` on ``P(None,'x','y')``."""
    if px != py:
        return jnp.zeros(w_loc.shape[:1], dtype=jnp.bool_)
    w_t = jnp.swapaxes(w_loc if px == 1 else to_transpose_partner(w_loc, px), -1, -2)
    fin = jax.lax.pmin(
        jnp.all(jnp.isfinite(w_loc), axis=(-2, -1)).astype(jnp.int32), ("x", "y"),
    ).astype(jnp.bool_)
    scale = jax.lax.pmax(jnp.max(jnp.abs(w_loc), axis=(-2, -1)), ("x", "y"))
    diff = jax.lax.pmax(jnp.max(jnp.abs(w_loc - w_t), axis=(-2, -1)), ("x", "y"))
    return fin & jnp.isfinite(scale) & jnp.isfinite(diff) & (diff <= float(tol) * jnp.maximum(scale, 1.0e-30))


def _subspace_face_bucket(
    mesh, n: int, max_w: int, *, room_bytes: float | None = None, itemsize: int = 16,
) -> tuple[int, int] | None:
    """Return ``(cert_width, ell)`` for 2D-face Hermitian subspace iteration, or ``None``.

    Requires ``n >= _SUBSPACE_EIGH_MIN_N``, square mesh with divisibility on ``n`` and
    ``ell``, ``ell < n // 2``, and a modest replicated ``(1, ell, ell)`` Gram/Ritz
    working set (``ell <= _SUBSPACE_FACE_MAX_ELL`` and ``10x`` eigh+broadcast working
    set ``<= max(64 MiB, 15% effective room)``).
    """
    n, max_w = int(n), int(max_w)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if (n < _SUBSPACE_EIGH_MIN_N or max_w < 1 or max_w > n
            or max_w * 10 > n or px != py or (n % px) or (n % py)):
        return None
    step = math.lcm(px, py)
    over = max(32, min(max_w // 2, 384))
    ell = -(-(max_w + over) // step) * step
    if ell <= max_w or ell >= n // 2 or ell > _SUBSPACE_FACE_MAX_ELL:
        return None
    rep_ws = 10 * int(itemsize) * ell * ell
    eff_room = _resolve_rep_eigh_room(room_bytes, use_live_room=True)
    if eff_room is not None and rep_ws > max(64 << 20, int(0.15 * eff_room)):
        return None
    return int(max_w), int(ell)


@lru_cache(maxsize=8)
def _take_face_slab(mesh, ndim: int):
    """Extract flat row ``idx`` as ``(1, n, n)`` from a 3D/4D face stack (zero comms)."""
    from jax import shard_map
    in_spec = P(*((None,) * (int(ndim) - 2)), "x", "y")
    out_spec = P(None, "x", "y")

    def _slice(a_loc, idx):
        a_3d = a_loc.reshape((-1,) + a_loc.shape[-2:])
        return jax.lax.dynamic_slice_in_dim(a_3d, idx, 1, axis=0)

    return jax.jit(
        shard_map(_slice, mesh=mesh, in_specs=(in_spec, P()), out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=32)
def _stack_face_slabs(mesh, leading: tuple[int, ...]):
    """Concatenate ``prod(leading)`` ``(1, n, r)`` face slabs into ``(*leading, n, r)`` (zero comms)."""
    from jax import shard_map
    k = int(math.prod(leading))
    in_spec = P(None, "x", "y")
    out_spec = P(*((None,) * len(leading)), "x", "y")

    def _join(*slabs):
        return jnp.concatenate(slabs, axis=0).reshape(leading + slabs[0].shape[-2:])

    return jax.jit(
        shard_map(_join, mesh=mesh, in_specs=(in_spec,) * k, out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=16)
def _flatten_face_leading(mesh):
    """Flatten face-layout ``(B, S, n, n)`` -> ``(B*S, n, n)`` rank-locally (zero comms)."""
    from jax import shard_map
    in_spec = P(None, None, "x", "y")
    out_spec = P(None, "x", "y")

    def _flat(a_loc):
        return a_loc.reshape((-1,) + a_loc.shape[-2:])

    return jax.jit(
        shard_map(_flat, mesh=mesh, in_specs=(in_spec,), out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=32)
def _unflatten_face_leading(mesh, leading: tuple[int, int]):
    """Restore face-layout ``(B*S, n, r)`` -> ``(B, S, n, r)`` rank-locally (zero comms)."""
    from jax import shard_map
    in_spec = P(None, "x", "y")
    out_spec = P(None, None, "x", "y")
    lead = (int(leading[0]), int(leading[1]))

    def _unflat(a_loc):
        return a_loc.reshape(lead + a_loc.shape[-2:])

    return jax.jit(
        shard_map(_unflat, mesh=mesh, in_specs=(in_spec,), out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=32)
def _leading_subspace_face_kernel(
    mesh,
    n: int,
    width: int,
    ell: int,
    rcond: float,
    multiplet_tol: float,
    dtype_name: str = "complex128",
):
    """Self-certified 2D-face Hermitian subspace iteration for ``(b, n, n)`` at ``P(None, 'x', 'y')``.

    Replaces full ``O(n^3)`` distributed ``cuSOLVERMp``/``ScaLAPACK`` ``eigh`` with
    SUMMA GEMMs + 2-pass Cholesky-QR (with automatic rank-deficient ``eigh`` fallback)
    + tiny ``ell x ell`` Rayleigh-Ritz ``checked_local_eigh`` broadcast from rank ``(0,0)``.
    Supports batched ``b >= 1`` stacks directly with per-row convergence flags,
    certifying exact Ritz residuals, unit norms, PSD ordering, boundary multiplets, and
    (whenever Gram fallback drops modes) zero action on the orthogonal complement so
    multi-scale / ``q = Gamma`` head-body spectra never silently lose modes.
    """
    from jax import shard_map

    n, width, ell = int(n), int(width), int(ell)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    m_loc, k_loc = n // px, ell // py
    rl, cl = ell // px, ell // py
    dt = jnp.dtype(dtype_name)
    eps = float(np.finfo(np.float64).eps)
    tiny = float(np.finfo(np.float64).tiny)
    tol_val = float(_SUBSPACE_FACE_TOL)
    tol_herm = float(distrib_la.roundoff_tol(n, dtype=np.dtype(dtype_name)))
    margin = max(1e-3, 100.0 * float(multiplet_tol))
    rcond_gate = 0.25 * float(rcond)
    denom_floor = max(100.0 * eps, float(rcond))
    comp_tol = max(64.0 * eps, 0.25 * float(rcond) / math.sqrt(float(max(n, 1))))
    # Flop-breakeven cap on Ritz rounds (3.0x accounts for GEMM vs cuSOLVERMp/ELPA syevd
    # throughput gap so genuine top-k spectra like infinity_selection never falsely bail out).
    max_rounds = max(
        8,
        min(
            _SUBSPACE_FACE_MAX_ROUNDS,
            int(round(3.0 * float(n) / max(1.0, float(ell)) / float(_SUBSPACE_FACE_STRIDE))),
        ),
    )

    mm = lambda a, b, **kw: distrib_la.matmul(
        a, b, mesh=mesh, backend="distributed", batched_route="auto", **kw
    )

    across = tuple((x * px + y, y * px + x) for x in range(px) for y in range(px))

    def _prepare_face_local(a_loc, sign):
        # Fuse adjoint ppermute, optional Hermitian projection, finite/Hermiticity checks,
        # and invalid-row masking into one shard_map so a_h and h_mat never materialize
        # as separate full-face buffers outside the shard_map (saves 2x full face).
        ah_loc = jnp.conj(
            jnp.swapaxes(
                a_loc if px == 1 else jax.lax.ppermute(a_loc, ("x", "y"), perm=across),
                -1,
                -2,
            )
        )
        a_fin = _rsvd_face_finite_local(a_loc)
        a_scale = jax.lax.pmax(jnp.max(jnp.abs(a_loc), axis=(-2, -1)), ("x", "y"))
        defect = jax.lax.pmax(jnp.max(jnp.abs(a_loc - ah_loc), axis=(-2, -1)), ("x", "y"))
        h_loc = jnp.where(sign != 0.0, (0.5 * sign) * (a_loc + ah_loc), a_loc)
        h_fin = _rsvd_face_finite_local(h_loc)
        h_scale = jax.lax.pmax(jnp.max(jnp.abs(h_loc), axis=(-2, -1)), ("x", "y"))
        fin_ok = a_fin & h_fin & jnp.isfinite(a_scale) & jnp.isfinite(h_scale)
        herm_ok = (sign != 0.0) | (fin_ok & (defect <= tol_herm * a_scale))
        is_zero = fin_ok & (h_scale == 0.0)
        h_work_loc = jnp.where(
            (fin_ok & herm_ok)[:, None, None], h_loc, jnp.zeros((), h_loc.dtype)
        )
        return h_work_loc, fin_ok, herm_ok, is_zero

    _init_omega_fn = shard_map(
        partial(_rsvd_face_probe_local, m_loc=m_loc, k_loc=k_loc, seed=_SUBSPACE_FACE_SEED, dtype=dt),
        mesh=mesh, in_specs=(P(None, "x", "y"),),
        out_specs=P(None, "x", "y"), check_vma=False,
    )
    _gather_small_fn = shard_map(
        partial(_rsvd_face_gather_small, ell=ell),
        mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
    )
    _tile_small_fn = shard_map(
        partial(_rsvd_face_tile_small, rl=rl, cl=cl),
        mesh=mesh, in_specs=(P(),), out_specs=P(None, "x", "y"), check_vma=False,
    )
    _col_norms_fn = shard_map(
        _rsvd_face_col_norms, mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
    )
    _scale_cols_fn = shard_map(
        _rsvd_face_scale_cols, mesh=mesh, in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"), check_vma=False,
    )
    _face_finite = shard_map(
        _rsvd_face_finite_local, mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
    )
    _prepare_face = shard_map(
        _prepare_face_local, mesh=mesh,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=(P(None, "x", "y"), P(), P(), P()), check_vma=False,
    )
    _eigh_r0_bcast = shard_map(
        partial(_solve_eigh_r0_bcast, px=px, py=py),
        mesh=mesh, in_specs=(P(),), out_specs=(P(), P()), check_vma=False,
    )
    _agree_bool = _rsvd_agree_bool_fn(mesh)
    _agree_bool_any = _rsvd_agree_bool_fn(mesh, any_rank=True)

    def _face_cholqr2(cur_y):
        return distrib_la.face_chol_qr2(cur_y, mesh, fallback_eigh=True, shifted=True)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(rep, face, rep))
    def _run(a, herm_sign):
        n_b = int(a.shape[0])
        h_work, fin_ok, herm_ok, is_zero_a = _prepare_face(a, herm_sign)

        def _ritz(x_cur):
            idx = jnp.arange(ell)[None, :]
            x_col_norms = _col_norms_fn(x_cur)
            row_dropped = _agree_bool_any(jnp.any(x_col_norms < 0.5, axis=-1))
            dropped_any = jnp.any(row_dropped)
            y_cur = mm(h_work, x_cur)
            t_rep = _gather_small_fn(mm(x_cur, y_cur, transa="C"))
            t_rep = 0.5 * (t_rep + jnp.conj(jnp.swapaxes(t_rep, -1, -2)))
            mu_asc, u_asc = _eigh_r0_bcast(t_rep)
            mu = mu_asc[:, ::-1]
            u = u_asc[:, :, ::-1]
            u_face = _tile_small_fn(u)
            v_cur = mm(x_cur, u_face)
            av_cur = mm(y_cur, u_face)
            res_norm = _col_norms_fn(av_cur - _scale_cols_fn(v_cur, mu))
            v_col_norms = _col_norms_fn(v_cur)
            v_norm = jnp.max(jnp.abs(mu), axis=-1, keepdims=True)
            denom = jnp.maximum(jnp.maximum(jnp.abs(mu), denom_floor * v_norm), tiny)
            res_col = res_norm / denom

            ref_lam = mu[:, width - 1:width]
            near_cut = (
                (idx >= width - 1)
                & (jnp.abs(mu - ref_lam) <= margin * jnp.maximum(jnp.abs(ref_lam), jnp.abs(mu)))
            )
            last_mult = jnp.max(jnp.where(near_cut, idx, width - 1), axis=-1, keepdims=True)
            guard_end = jnp.minimum(ell - 1, last_mult + 1)
            req = (idx <= guard_end) & ((mu > rcond_gate * v_norm) | (idx == 0))

            row_res = jnp.max(jnp.where(req, res_col, 0.0), axis=-1)
            v_unit_ok = jnp.all(
                jnp.where(req & (v_norm > 0.0), jnp.abs(v_col_norms - 1.0) <= 1e-6, True),
                axis=-1,
            )
            psd_ok = mu[:, -1] >= -1e-8 * v_norm[:, 0]
            nonzero_ok = (v_norm[:, 0] > 0.0) | is_zero_a
            finite_ok = (
                jnp.all(jnp.isfinite(mu), axis=-1)
                & jnp.all(jnp.isfinite(u), axis=(-2, -1))
                & jnp.isfinite(row_res)
                & _face_finite(v_cur)
            )

            # When Gram-eigh fallback dropped columns (rank < ell OR multi-scale / q=Gamma
            # head-body spectrum with kappa > 1e6), certify that H acts as zero on the
            # orthogonal complement (I - V_act V_act^H) for rows that dropped columns.
            # Zero cost on the CholQR2 fast path (dropped_any == False).
            def _certify_complement(_):
                # Regenerate deterministic probe from _SUBSPACE_FACE_SEED instead of keeping
                # omega live across the entire while_loop (frees 1 full panel every iteration).
                omega_c = _init_omega_fn(h_work)
                act_mask = (v_col_norms > 0.5).astype(jnp.float64)
                v_act = _scale_cols_fn(v_cur, act_mask)
                z1 = omega_c - mm(v_act, _tile_small_fn(_gather_small_fn(mm(v_act, omega_c, transa="C"))))
                z_p = z1 - mm(v_act, _tile_small_fn(_gather_small_fn(mm(v_act, z1, transa="C"))))
                hz = mm(h_work, z_p)
                z_norms = _col_norms_fn(z_p)
                hz_norms = _col_norms_fn(hz)
                live_z = z_norms > 1e-6 * jnp.maximum(jnp.max(z_norms, axis=-1, keepdims=True), tiny)
                ratio_z = jnp.where(
                    live_z,
                    hz_norms / jnp.maximum(z_norms * jnp.maximum(v_norm, tiny), tiny),
                    0.0,
                )
                comp_max = jnp.max(ratio_z, axis=-1)
                return jnp.isfinite(comp_max) & (comp_max <= comp_tol)

            comp_raw = jax.lax.cond(
                dropped_any,
                _certify_complement,
                lambda _: jnp.ones((n_b,), dtype=jnp.bool_),
                None,
            )
            comp_ok = (~row_dropped) | comp_raw
            row_ok = (
                (row_res <= tol_val) & v_unit_ok & psd_ok & nonzero_ok
                & finite_ok & comp_ok & fin_ok & herm_ok
            )
            can_iter = (
                psd_ok & nonzero_ok & finite_ok & comp_ok
                & fin_ok & herm_ok & (~is_zero_a)
            )

            mu_edge = jnp.maximum(mu[:, ell - 1], 0.0)
            mu_req_min = jnp.min(jnp.where(req, mu, jnp.inf), axis=-1)
            rho = jnp.where(
                jnp.isfinite(mu_req_min) & (mu_req_min > 0.0),
                jnp.minimum(mu_edge / jnp.maximum(mu_req_min, tiny), 1.0),
                0.0,
            )
            return y_cur, mu, v_cur, row_ok, can_iter, row_res, rho

        def _need_more(carry):
            _, _, _, row_ok, can_iter, row_res, prev_res, rho, it = carry
            first_go = (it == jnp.int32(0)) & jnp.any(can_iter)
            rnd = jnp.maximum(jnp.int32(0), it - jnp.int32(1))
            rem_steps = (
                jnp.maximum(0, max_rounds - 1 - rnd).astype(jnp.float64)
                * float(_SUBSPACE_FACE_STRIDE)
            )
            obs_ratio = jnp.where(
                (it >= jnp.int32(2)) & jnp.isfinite(prev_res) & (prev_res > 0.0),
                jnp.clip(
                    jnp.power(
                        jnp.maximum(row_res / jnp.maximum(prev_res, tiny), 1e-30),
                        1.0 / float(_SUBSPACE_FACE_STRIDE),
                    ),
                    0.0,
                    1.0,
                ),
                0.0,
            )
            eff_rho = jnp.where(it >= jnp.int32(2), jnp.minimum(rho, obs_ratio), rho)
            can_reach = (
                (it < jnp.int32(2))
                | (
                    (eff_rho < 0.995)
                    & (row_res * jnp.power(jnp.maximum(eff_rho, 1e-30), rem_steps) <= 1000.0 * tol_val)
                )
            )
            need_row = (~row_ok) & can_iter & can_reach
            more_go = (
                (it > jnp.int32(0))
                & jnp.any(need_row)
                & (it < jnp.int32(max_rounds))
            )
            return _agree_bool(first_go | more_go)

        def _loop_body(carry):
            y_or_omega, mu_prev, v_prev, ok_prev, _, row_res_prev, _, _, it = carry
            is_first = it == jnp.int32(0)
            n_steps = jnp.where(
                is_first,
                jnp.int32(_SUBSPACE_FACE_INIT_STEPS + 1),
                jnp.int32(_SUBSPACE_FACE_STRIDE),
            )

            def _power_step(k, cur):
                cur_in = jax.lax.cond(
                    k == jnp.int32(0),
                    lambda x: x,
                    lambda x: mm(h_work, x),
                    cur,
                )
                return _face_cholqr2(cur_in)

            x_next = jax.lax.fori_loop(jnp.int32(0), n_steps, _power_step, y_or_omega)
            y_cur, mu_c, v_c, ok_c, can_c, res_c, rho_c = _ritz(x_next)
            # Freeze already-certified rows in multi-row batches so subsequent rounds
            # driven by slower rows cannot bounce a converged row above tolerance.
            keep_prev = (~is_first) & ok_prev
            mu_out = jnp.where(keep_prev[:, None], mu_prev, mu_c)
            v_out = jnp.where(keep_prev[:, None, None], v_prev, v_c)
            ok_out_it = keep_prev | ok_c
            return y_cur, mu_out, v_out, ok_out_it, can_c, res_c, row_res_prev, rho_c, it + jnp.int32(1)

        init_ok = is_zero_a & fin_ok & herm_ok
        init_can = (~is_zero_a) & fin_ok & herm_ok
        init_omega = _init_omega_fn(h_work)
        init_carry = (
            init_omega,
            jnp.zeros((n_b, ell), dtype=jnp.float64),
            jnp.zeros_like(init_omega),
            init_ok,
            init_can,
            jnp.full((n_b,), jnp.inf, dtype=jnp.float64),
            jnp.full((n_b,), jnp.inf, dtype=jnp.float64),
            jnp.zeros((n_b,), dtype=jnp.float64),
            jnp.int32(0),
        )
        _, mu_fin, v_fin, ok_fin, _, _, _, _, _ = jax.lax.while_loop(
            _need_more, _loop_body, init_carry
        )
        ok_out = _agree_bool(
            ok_fin & _face_finite(v_fin) & jnp.all(jnp.isfinite(mu_fin), axis=-1)
        )
        return mu_fin, v_fin, ok_out

    return _run


@lru_cache(maxsize=16)
def _descending(mesh, width):
    """``(gamma, u) -> `` the ``width`` largest values and their vectors, the largest first."""
    def flip(gamma, u):
        return gamma[:, ::-1][:, :width], u[..., ::-1]
    return jax.jit(flip, out_shardings=(NamedSharding(mesh, P()), NamedSharding(mesh, P(None, "x", "y"))))


#: Products with W before the first check of a wide selection. A check costs as much as five of them here
#: (1.1 s and 0.24 s with 20,000 centroids on four A100), twice as much as for the pencil's Gram matrix.
_WIDE_SUBSPACE_PRODUCTS = 8


def _wide_subspace_kernel(mesh, n, width, *, parents, eigh_plan, column_extent, rcond, hermitian=None):
    """``(kernel, width, columns)`` for more leading directions than :func:`_leading_subspace_face_kernel`
    takes, whose small matrices sit whole on every process; None where the eigensolver is as good.

    The imaginary supports ask for a quarter of the spectrum and infinity for an eighth. The kernel is
    ``tangential_execution.face_kept_subspace`` with its own acceptance: the states W Q and dW Q are
    exact for any directions Q, which only have to hold the weight of the leading ones. ``kernel(matrix,
    sign)`` returns ``columns`` > ``width`` values, the largest first, their vectors and the verdict; a
    refused result goes to the eigensolver.
    """
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_execution import SUBSPACE_ERROR, _mesh_eigh, face_kept_subspace, kept_by_iteration
    columns = int(column_extent(int(width) + 1))       # one more at least, so that a cut multiplet shows
    if not kept_by_iteration(mesh, n, width, eigh_plan, parents) or columns >= n // 2:
        return None

    def kernel(matrix, sign):
        def small(m):
            # Side 7,168 on 16 A100 (4 nodes): 0.8 s on one of them, 3.2 s over the mesh.
            spread = distrib_la.mesh_is_faster("eigh", 1, m, mesh, matrix.dtype)
            return _mesh_eigh(mesh, m, "auto") if spread else _local_eigenplan(mesh, m)
        projected = hermitian(matrix) if hermitian is not None else _herm_sign_jit(matrix.sharding)(matrix, sign)
        gamma, u, action, receipt = face_kept_subspace(
            projected, columns, kept=int(width), mesh=mesh, cut=rcond, products=_WIDE_SUBSPACE_PRODUCTS,
            eigh_plan=small)
        found = (f"  pole fit: {int(width)} of {n} directions from {receipt['products']} products with "
                 f"{receipt['columns']} columns, the last value uncertain by {receipt['value_error'][-1]:.1e} of itself")
        if gamma is None:
            log.info(f"{found} (accepted: {SUBSPACE_ERROR:.0e}); solving the whole eigenproblem")
            safe_delete_owned(projected, matrix)
            return np.zeros((1, columns)), None, np.zeros(1, dtype=bool)
        log.debug(found)
        safe_delete(action)
        return (*_descending(mesh, columns)(gamma, u), np.ones(1, dtype=bool))
    return kernel, int(width), columns


@lru_cache(maxsize=16)
def _herm_sign_jit(out_sharding=None):
    """Cached Hermitian projection ``0.5 * sign * (a + a^H)`` preserving input sharding."""
    def _herm_sign_apply(a, sign):
        return (0.5 * sign) * (a + jnp.conj(jnp.swapaxes(a, -1, -2)))
    if out_sharding is not None:
        return jax.jit(_herm_sign_apply, out_shardings=out_sharding)
    return jax.jit(_herm_sign_apply)


def clear_precompile_cache() -> None:
    """Clear cached direction-selection precompile-ahead futures."""
    _PRECOMPILED_AHEAD.clear()


def _compile_ahead_once(fn, *args):
    """Deduplicated ``compile_ahead`` returning the cached future on repeated signatures."""
    from common.jax_compile_cache import compile_ahead
    sig = (fn, jax.tree.structure(args), tuple(
        (tuple(x.shape), str(x.dtype), getattr(x, "sharding", None))
        if hasattr(x, "shape") else x for x in jax.tree.leaves(args)))
    fut = _PRECOMPILED_AHEAD.get(sig)
    if fut is not None:
        return fut
    fut = compile_ahead(fn, *args)
    _PRECOMPILED_AHEAD[sig] = fut
    return fut


@lru_cache(maxsize=32)
def _leading_dense_batch_kernel(
    mesh, n: int, native_eigh, dtype_name: str = "complex128",
):
    """Canonical ``(P, n, n)`` checked rank-local dense Hermitian eigh with dynamic ``herm_sign``.

    Matches :func:`distrib_la.leading_eigenvectors` batch-layout contract bit for
    bit (Hermiticity + finiteness check within ``distrib_la.roundoff_tol``, exact
    zeroing of synthetic rows ``>= real_rows``, descending eigenpairs) while
    unifying ``herm_sign in (+1, -1, 0)`` and all batch/sub-axis shapes into ONE
    compiled executable per ``(mesh, n, dtype)``.
    """
    from jax import shard_map
    py = int(mesh.shape["y"])
    batch = P(("x", "y"), None, None)
    rep = NamedSharding(mesh, P())
    out_v = NamedSharding(mesh, batch)
    tol_herm = float(distrib_la.roundoff_tol(int(n), dtype=np.dtype(dtype_name)))

    def _local(a_loc, real_rows, herm_sign):
        local_b = int(a_loc.shape[0])
        r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
        live = (r * local_b + jnp.arange(local_b)) < real_rows
        a = jnp.where(live[:, None, None], a_loc, jnp.zeros((), a_loc.dtype))
        a_herm = (0.5 * herm_sign) * (a + jnp.conj(jnp.swapaxes(a, -1, -2)))
        a = jnp.where(herm_sign != 0.0, a_herm, a)
        defect = jnp.max(jnp.abs(a - jnp.conj(jnp.swapaxes(a, -1, -2))), axis=(-2, -1))
        scale = jnp.max(jnp.abs(a), axis=(-2, -1))
        valid = jnp.all(jnp.isfinite(scale) & (defect <= tol_herm * scale))

        def _solve(val):
            w_asc, v_asc = native_eigh(val)
            return w_asc[:, ::-1], v_asc[:, :, ::-1]

        def _refuse(val):
            return (jnp.full(val.shape[:-1], jnp.nan, dtype=val.real.dtype),
                    jnp.zeros_like(val))

        lam_loc, v_loc = jax.lax.cond(valid, _solve, _refuse, a)
        v_fin = jnp.all(jnp.isfinite(v_loc), axis=(-2, -1))
        lam_loc = jnp.where(
            live[:, None],
            jnp.where(v_fin[:, None], lam_loc, jnp.nan),
            jnp.zeros((), lam_loc.dtype),
        )
        v_loc = jnp.where(live[:, None, None], v_loc, jnp.zeros((), v_loc.dtype))
        lam_all = jax.lax.all_gather(lam_loc, ("x", "y"), axis=0, tiled=True)
        return lam_all, v_loc

    mapped = shard_map(
        _local, mesh=mesh, in_specs=(batch, P(), P()), out_specs=(P(), batch),
        check_vma=False,
    )
    return jax.jit(mapped, out_shardings=(rep, out_v))


@lru_cache(maxsize=16)
def _flatten_batch_leading(mesh):
    """Flatten batch-layout ``(B, S, n, n)`` -> ``(B*S, n, n)`` rank-locally (zero comms)."""
    from jax import shard_map
    in_spec = P(("x", "y"), None, None, None)
    out_spec = P(("x", "y"), None, None)

    def _flat(a_loc):
        return a_loc.reshape((-1,) + a_loc.shape[-2:])

    return jax.jit(
        shard_map(_flat, mesh=mesh, in_specs=(in_spec,), out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=32)
def _unflatten_batch_leading(mesh, leading_local: tuple[int, ...]):
    """Restore rank-local ``(local_b*S, n, r)`` -> ``(local_b, S, n, r)`` (zero comms)."""
    from jax import shard_map
    in_spec = P(("x", "y"), None, None)
    out_spec = P(("x", "y"), *((None,) * (len(leading_local) + 1)))

    def _unflat(a_loc):
        return a_loc.reshape(leading_local + a_loc.shape[-2:])

    return jax.jit(
        shard_map(_unflat, mesh=mesh, in_specs=(in_spec,), out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=16)
def _take_batch_slab(mesh, ndim: int):
    """Extract local slab ``s`` ``(P, n, n)`` from batch-layout ``(B,[S,]n,n)`` (zero comms)."""
    from jax import shard_map
    in_spec = P(("x", "y"), *((None,) * (int(ndim) - 1)))
    out_spec = P(("x", "y"), None, None)

    def _slice(a_loc, s):
        a_3d = a_loc.reshape((-1,) + a_loc.shape[-2:])
        return jax.lax.dynamic_slice_in_dim(a_3d, s, 1, axis=0)

    return jax.jit(
        shard_map(_slice, mesh=mesh, in_specs=(in_spec, P()), out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


@lru_cache(maxsize=32)
def _join_batch_slabs(mesh, leading_local: tuple[int, ...], ndim: int):
    """Concatenate ``k`` rank-local ``(P, n, r)`` slabs into ``(*leading, n, r)`` (zero comms)."""
    from jax import shard_map
    k = int(math.prod(leading_local))
    in_spec = P(("x", "y"), None, None)
    out_spec = P(("x", "y"), *((None,) * (int(ndim) - 1)))

    def _join(*slabs):
        return jnp.concatenate(slabs, axis=0).reshape(leading_local + slabs[0].shape[-2:])

    return jax.jit(
        shard_map(_join, mesh=mesh, in_specs=(in_spec,) * k, out_specs=out_spec, check_vma=False),
        out_shardings=NamedSharding(mesh, out_spec),
    )


def _native_eigh_for_batch(mesh, n: int, eigh_plan):
    try:
        return eigh_plan.native_fn
    except (AttributeError, NotImplementedError):
        return distrib_la.plan(
            "eigh", mesh, n=int(n), backend="off", batched_route="batch_reshard"
        ).native_fn


def precompile_subspace_eigh_ahead(mesh, n_batch: int, n: int, width: int, *,
                                   rcond: float | None = None, multiplet_tol: float = 1e-6,
                                   n_sub: int | None = None, herm_sign: float = 0.0):
    """Overlap batched ``(n_flat, n, n)`` ``_leading_subspace_batch_kernel`` XLA compile with I/O."""
    del herm_sign
    n, width = int(n), int(width)
    bucket = _subspace_bucket(n, width)
    if bucket is None:
        return None
    cert_w, ell = bucket
    if rcond is None:
        rcond = n * float(np.finfo(np.float64).eps)
    S = jax.ShapeDtypeStruct
    n_flat = int(n_batch) * (int(n_sub) if n_sub is not None else 1)
    shape = (n_flat, n, n)
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    rep_sh = NamedSharding(mesh, P())
    fn = _leading_subspace_batch_kernel(
        mesh, n, cert_w, ell, float(rcond), float(multiplet_tol))
    return _compile_ahead_once(fn, S(shape, jnp.complex128, sharding=batch_sh),
                               S((), jnp.int32, sharding=rep_sh),
                               S((), jnp.float64, sharding=rep_sh))


def precompile_leading_eigh_ahead(mesh, n_batch: int, n: int, width: int, *,
                                  native_eigh=None, rcond: float | None = None,
                                  multiplet_tol: float = 1e-6,
                                  n_sub: int | None = None, herm_sign: float = 0.0):
    """Overlap canonical ``(P, n, n)`` batch-layout leading-eigenvector compile."""
    n, width = int(n), int(width)
    if width < 1 or width > n:
        return None
    if _subspace_bucket(n, width) is not None:
        return precompile_subspace_eigh_ahead(
            mesh, n_batch, n, width, rcond=rcond, multiplet_tol=multiplet_tol,
            n_sub=n_sub, herm_sign=herm_sign)
    if native_eigh is None:
        native_eigh = distrib_la.plan(
            "eigh", mesh, n=n, backend="off", batched_route="batch_reshard"
        ).native_fn
    S = jax.ShapeDtypeStruct
    shape = (int(mesh.size), n, n)
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    rep_sh = NamedSharding(mesh, P())
    fn = _leading_dense_batch_kernel(mesh, n, native_eigh, "complex128")
    return _compile_ahead_once(fn, S(shape, jnp.complex128, sharding=batch_sh),
                               S((), jnp.int32, sharding=rep_sh),
                               S((), jnp.float64, sharding=rep_sh))


def precompile_constructor_entry_ahead(mesh, *, n: int, logical_n: int, n_batch: int,
                                       n_dense_fit: int, recipe, native_eigh=None):
    """Overlap Round-0 direction-selection compiles with ``spole.bank`` / HDF5 opens."""
    n, logical_n, n_batch, n_dense_fit = int(n), int(logical_n), int(n_batch), int(n_dense_fit)
    if n_batch < 1 or n < 1:
        return []
    tol = float(recipe["multiplet_relative_tolerance"])
    futs = []
    inf_w = min(logical_n, max(1, int(recipe["infinity_width"])))
    futs.append(precompile_leading_eigh_ahead(
        mesh, n_batch, n, inf_w, native_eigh=native_eigh, multiplet_tol=tol, herm_sign=1.0))
    if n_dense_fit > 0:
        imag_w = min(logical_n, max(1, int(recipe["imaginary_width"])))
        futs.append(precompile_leading_eigh_ahead(
            mesh, n_batch, n, imag_w, native_eigh=native_eigh,
            rcond=recipe.get("imaginary_direction_floor"), multiplet_tol=tol,
            n_sub=n_dense_fit, herm_sign=-1.0))
    return [f for f in futs if f is not None]


def leading_response_directions(matrix, width, **kwargs):
    """Select within the PSD response's resolved support before Gram equilibration.

    A requested width can exceed the response rank. Exclude eigenvalues below
    the dense eigensystem's n*eps relative resolution, not weak Gram modes or
    negative poles; all downstream physical gates remain unchanged.

    For large batch-layout stacks (``n >= _SUBSPACE_EIGH_MIN_N``) whose
    requested width is well below ``n`` (``ell < n // 2``), routes through
    deterministic :func:`distrib_la.batched_hermitian_subspace_eigh` (pure
    batched GEMMs + CholQR2, avoiding full ``n x n`` ``syevd``) while
    preserving exact ``rcond`` support gating and boundary multiplet closure,
    falling back transparently to :func:`distrib_la.leading_eigenvectors`
    otherwise.
    """
    herm_sign = float(kwargs.pop("herm_sign", 0.0))
    herm_fallback = kwargs.pop("_herm_fallback", None)
    min_extent = kwargs.pop("min_extent", None)
    floor = kwargs.pop("floor", None)
    rcond = matrix.shape[-1] * np.finfo(np.float64).eps if floor is None else float(floor)

    def fallback():
        fb_kwargs = dict(kwargs)
        face_mode = is_face_stack(matrix)
        face_real = fb_kwargs.pop("real_rows", None) if face_mode else None
        if min_extent is not None and fb_kwargs.get("column_extent") is not None:
            orig_ce = fb_kwargs["column_extent"]
            fb_kwargs["column_extent"] = lambda w: max(int(orig_ce(w)), int(min_extent))

        def _solve_one(mat_in, sub_w):
            mat = mat_in
            if herm_sign != 0.0:
                if herm_fallback is not None:
                    mat = herm_fallback(mat)
                elif isinstance(mat, jax.core.Tracer):
                    mat = (0.5 * herm_sign) * (mat + jnp.conj(jnp.swapaxes(mat, -1, -2)))
                else:
                    mat = _herm_sign_jit(getattr(mat, "sharding", None))(mat, np.float64(herm_sign))
            if is_face_stack(mat):
                return distrib_la.leading_eigenvectors(
                    mat, sub_w, rcond=rcond, real_rows=None, **fb_kwargs)
            return distrib_la.leading_eigenvectors(
                mat, sub_w, rcond=rcond, **fb_kwargs)

        if face_mode:
            eigh_p = fb_kwargs.get("eigh_plan")
            mesh_f = None if eigh_p is None else eigh_p.mesh
            if (mesh_f is not None and matrix.ndim in (3, 4)
                    and face_real is not None and 0 < int(face_real) < int(matrix.shape[0])):
                def _run_face(sub_m):
                    sub_w = (np.asarray(width)[:int(face_real)]
                             if isinstance(width, (tuple, list, np.ndarray)) else width)
                    return _solve_one(sub_m, sub_w)
                return _slice_and_pad_face_real(matrix, int(face_real), _run_face, mesh=mesh_f)
        return _solve_one(matrix, width)

    eigh_plan = kwargs.get("eigh_plan")
    column_extent = kwargs.get("column_extent")
    if (isinstance(matrix, jax.core.Tracer)
            or eigh_plan is None or column_extent is None
            or matrix.ndim not in (3, 4)
            or matrix.shape[-2] != matrix.shape[-1]):
        return fallback()
    mesh = eigh_plan.mesh
    sharding = getattr(matrix, "sharding", None)
    if is_face_stack(matrix):
        face_spec = P(*((None,) * (matrix.ndim - 2)), "x", "y")
        if (matrix.dtype not in (jnp.complex128, jnp.float64)
                or not isinstance(sharding, NamedSharding)
                or not sharding.is_equivalent_to(NamedSharding(mesh, face_spec), matrix.ndim)):
            return fallback()
        real_rows_f = kwargs.get("real_rows")
        if real_rows_f is not None:
            real_f = int(real_rows_f)
            if real_f <= 0:
                return fallback()
            if real_f < int(matrix.shape[0]):
                def _run_face_real(sub_m):
                    if isinstance(width, (tuple, list, np.ndarray)):
                        w_arr = np.asarray(width)
                        if w_arr.ndim == 1 and matrix.ndim == 4 and w_arr.size == int(matrix.shape[0]) * int(matrix.shape[1]):
                            sub_w = w_arr.reshape(matrix.shape[:2])[:real_f]
                        else:
                            sub_w = w_arr[:real_f]
                    else:
                        sub_w = width
                    sub_kw = dict(kwargs)
                    sub_kw["real_rows"] = None
                    sub_kw["herm_sign"] = herm_sign
                    if herm_fallback is not None:
                        sub_kw["_herm_fallback"] = herm_fallback
                    if min_extent is not None:
                        sub_kw["min_extent"] = min_extent
                    return leading_response_directions(sub_m, sub_w, floor=floor, **sub_kw)
                return _slice_and_pad_face_real(matrix, real_f, _run_face_real, mesh=mesh)
        n = int(matrix.shape[-1])
        leading = tuple(int(d) for d in matrix.shape[:-2])
        n_flat = int(np.prod(leading))
        if isinstance(width, (tuple, list, np.ndarray)):
            widths_flat = tuple(int(v) for v in np.asarray(width).reshape(-1))
            if len(widths_flat) != n_flat or any(v < 1 or v > n for v in widths_flat):
                return fallback()
            max_w = max(widths_flat)
        else:
            w_int = int(width)
            if not 1 <= w_int <= n:
                return fallback()
            widths_flat = (w_int,) * n_flat
            max_w = w_int
        multiplet_tol = float(kwargs.get("multiplet_tol", 1e-6))
        if not math.isfinite(multiplet_tol) or multiplet_tol < 0.0:
            return fallback()
        itemsize = int(jnp.dtype(matrix.dtype).itemsize)
        _plan_bud = getattr(eigh_plan, "budget_bytes", None)
        _eff_room = _resolve_rep_eigh_room(_plan_bud, use_live_room=True)
        bucket = _subspace_face_bucket(
            mesh, n, max_w, room_bytes=_eff_room, itemsize=itemsize,
        )
        wide = None
        if bucket is None:
            wide = _wide_subspace_kernel(mesh, n, max_w, parents=n_flat, eigh_plan=eigh_plan,
                                         column_extent=column_extent, rcond=float(rcond),
                                         hermitian=herm_fallback) if herm_sign != 0.0 else None
            if wide is None:
                return fallback()
        cert_w, ell = bucket or wide[1:]
        _sr_parallel = False
        if (n_flat >= 2
                and n < _SUBSPACE_FACE_BATCH_MIN_N
                and (
                    _plan_bud is not None
                    or getattr(eigh_plan, "batched_route", None) == distrib_la.ROUTE_BATCH_RESHARD
                )
                and callable(getattr(eigh_plan, "stack_route", None))):
            try:
                sr = eigh_plan.stack_route((n_flat, n, n), matrix.dtype, traced=False)
            except (AttributeError, TypeError, ValueError):
                sr = None
            _sr_parallel = bool(
                sr is not None and sr.route == distrib_la.ROUTE_BATCH_RESHARD and int(sr.rounds) < n_flat
            )
        # Small multi-matrix stacks where ROUTE_BATCH_RESHARD runs local eigh in parallel
        # across GPUs use that route; large face matrices (N >= 4096) saturate GPU SMs/CUs
        # at b = 1, so always walk one (1, n, n) slab at a time (1x HBM, zero batch cliffs).
        if _sr_parallel:
            return fallback()
        rep_sh = NamedSharding(mesh, P())
        herm_dev = device_put_process_local_cached(np.float64(herm_sign), rep_sh)
        dt_name = str(np.dtype(matrix.dtype))
        kernel = wide[0] if wide is not None else _leading_subspace_face_kernel(
            mesh, n, cert_w, ell, float(rcond), multiplet_tol, dt_name
        )
        v_rows: list = []
        lam_rows: list[np.ndarray] = []
        counts: list[int] = []
        sel_rows: list = []

        def _cleanup_face_temps():
            safe_delete(*v_rows, *sel_rows)
            v_rows.clear()
            sel_rows.clear()

        def _solve_face_fallback_row(slab_1q, w_i):
            fb_kw = dict(kwargs)
            fb_kw.pop("real_rows", None)
            if min_extent is not None and fb_kw.get("column_extent") is not None:
                orig_ce = fb_kw["column_extent"]
                fb_kw["column_extent"] = lambda w: max(int(orig_ce(w)), int(min_extent))
            mat_fb = slab_1q
            if herm_sign != 0.0:
                if herm_fallback is not None:
                    mat_fb = herm_fallback(mat_fb)
                else:
                    mat_fb = _herm_sign_jit(getattr(mat_fb, "sharding", None))(
                        mat_fb, herm_dev
                    )
            try:
                return distrib_la.leading_eigenvectors(
                    mat_fb, int(w_i), rcond=rcond, real_rows=None, **fb_kw
                )
            finally:
                safe_delete_owned(mat_fb, slab_1q)

        def _pack_face_spectra(rows_spec, rows_cnt):
            if matrix.ndim == 4:
                s0, s1 = leading
                return tuple(
                    tuple(np.array(rows_spec[i * s1 + j][:rows_cnt[i * s1 + j]], dtype=np.float64, copy=True)
                          for j in range(s1))
                    for i in range(s0)
                )
            return tuple(
                np.array(rows_spec[i][:rows_cnt[i]], dtype=np.float64, copy=True)
                for i in range(n_flat)
            )

        slicer = None if (matrix.ndim == 3 and n_flat == 1) else _take_face_slab(mesh, matrix.ndim)
        row_is_fb = []
        try:
            for i in range(n_flat):
                slab_i = matrix if slicer is None else slicer(matrix, device_index(mesh, i))
                need_row_fb = False
                try:
                    mu_i, v_i, ok_i = kernel(slab_i, herm_dev)
                    mu_h, ok_h = jax.device_get((mu_i, ok_i))
                    row = np.asarray(mu_h, dtype=np.float64).reshape(-1)
                    if not bool(np.asarray(ok_h).reshape(-1)[0]) or not np.all(np.isfinite(row)):
                        need_row_fb = True
                    else:
                        scale = float(np.max(np.abs(row)))
                        above = int(np.count_nonzero(row > rcond * scale)) if scale > 0.0 else 0
                        c = min(widths_flat[i], above)
                        c = _close_hermitian_cut(row, c, multiplet_tol)
                        if c >= ell:
                            need_row_fb = True
                    if need_row_fb:
                        safe_delete(v_i)
                        if n_flat == 1:
                            _cleanup_face_temps()
                            return fallback()
                        # Per-row fallback: keep all already-converged slabs intact!
                        q_fb, s_fb = _solve_face_fallback_row(slab_i, widths_flat[i])
                        row_fb = np.asarray(s_fb[0], dtype=np.float64)
                        v_rows.append(q_fb)
                        lam_rows.append(row_fb)
                        counts.append(int(row_fb.size))
                        row_is_fb.append(True)
                    else:
                        v_rows.append(v_i)
                        lam_rows.append(row)
                        counts.append(int(c))
                        row_is_fb.append(False)
                finally:
                    safe_delete_owned(slab_i, matrix)

            largest = max(counts) if counts else 0
            extent = int(column_extent(largest))
            if min_extent is not None:
                extent = max(extent, int(min_extent))
            if extent < largest or extent < 1 or extent % int(mesh.shape["y"]):
                _cleanup_face_temps()
                return fallback()

            from common.collectives import device_put_process_local
            selector = _rsvd_select_face_columns(mesh, extent)
            for i in range(n_flat):
                v_i = v_rows[i]
                v_rows[i] = None
                if row_is_fb[i] and int(v_i.shape[-1]) == extent:
                    sel_rows.append(v_i)
                else:
                    c_dev = device_put_process_local(np.asarray([counts[i]], dtype=np.int64), rep_sh)
                    sel_rows.append(selector(v_i, c_dev))
                    safe_delete(v_i)
            if matrix.ndim == 3 and n_flat == 1:
                q_out = sel_rows.pop()
            else:
                q_out = _stack_face_slabs(mesh, leading)(*sel_rows)
                _cleanup_face_temps()
        except BaseException:
            _cleanup_face_temps()
            raise

        return q_out, _pack_face_spectra(lam_rows, counts)

    batch_sharding = NamedSharding(mesh, P(("x", "y"), *((None,) * (matrix.ndim - 1))))
    if not (isinstance(sharding, NamedSharding)
            and sharding.is_equivalent_to(batch_sharding, matrix.ndim)):
        return fallback()
    n = int(matrix.shape[-1])
    leading = tuple(int(d) for d in matrix.shape[:-2])
    n_flat = int(np.prod(leading))
    if isinstance(width, (tuple, list, np.ndarray)):
        widths_flat = tuple(int(v) for v in np.asarray(width).reshape(-1))
        if len(widths_flat) != n_flat or any(v < 0 or v > n for v in widths_flat) or max(widths_flat) < 1:
            return fallback()
        max_w = max(widths_flat)
    else:
        w_int = int(width)
        if not 1 <= w_int <= n:
            return fallback()
        widths_flat = (w_int,) * n_flat
        max_w = w_int
    multiplet_tol = float(kwargs.get("multiplet_tol", 1e-6))
    if not math.isfinite(multiplet_tol) or multiplet_tol < 0.0:
        return fallback()
    real_rows = kwargs.get("real_rows")
    flat_real = (
        n_flat if real_rows is None
        else int(real_rows) * (int(leading[1]) if matrix.ndim == 4 else 1)
    )
    ndev = int(mesh.size)
    if int(leading[0]) % ndev != 0:
        return fallback()
    k = n_flat // ndev
    bucket = _subspace_bucket(n, max_w)
    use_subspace = bucket is not None
    ell = bucket[1] if use_subspace else n
    rep_sh = NamedSharding(mesh, P())
    herm_dev = device_put_process_local_cached(np.float64(herm_sign), rep_sh)
    if use_subspace:
        kernel = _leading_subspace_batch_kernel(
            mesh, n, bucket[0], ell, float(rcond), multiplet_tol)
    else:
        native_eigh = _native_eigh_for_batch(mesh, n, eigh_plan)
        kernel = _leading_dense_batch_kernel(
            mesh, n, native_eigh, str(np.dtype(matrix.dtype)))
    if use_subspace:
        # Keep the full (n_flat, n, n) batch intact for subspace iteration so
        # multi-sample stacks (e.g. 4 imaginary samples) saturate wide GPU CUs
        # in one batched GEMM/eigh dispatch (M1 and imag already have distinct
        # native (cert_w, ell), so slabbing saved 0 compiles while hurting ROCm).
        mat_3d = _flatten_batch_leading(mesh)(matrix) if matrix.ndim == 4 else matrix
        lam_dev, v_dev, ok_dev = kernel(mat_3d, device_index(mesh, flat_real), herm_dev)
        lam_host, ok_host = jax.device_get((lam_dev, ok_dev))
        lam_host = np.asarray(lam_host, dtype=np.float64)
        ok_host = np.asarray(ok_host, dtype=bool)
        if not np.all(ok_host) or not np.all(np.isfinite(lam_host)):
            return fallback()
        v_slabs = [v_dev]
    elif k == 1:
        lam_dev, v_dev = kernel(matrix, device_index(mesh, flat_real), herm_dev)
        lam_host = np.asarray(jax.device_get(lam_dev), dtype=np.float64)
        if not np.all(np.isfinite(lam_host)):
            return fallback()
        v_slabs = [v_dev]
    else:
        slicer = _take_batch_slab(mesh, matrix.ndim)
        lam_slabs, v_slabs = [], []
        for s in range(k):
            slab_real = 0 if flat_real <= s else min(ndev, (flat_real - 1 - s) // k + 1)
            a_s = slicer(matrix, device_index(mesh, s))
            lam_s, v_s = kernel(a_s, device_index(mesh, slab_real), herm_dev)
            lam_slabs.append(lam_s)
            v_slabs.append(v_s)
        lam_hosts = jax.device_get(tuple(lam_slabs))
        lam_host = np.stack([np.asarray(x, dtype=np.float64) for x in lam_hosts], axis=1).reshape((n_flat, -1))
        if not np.all(np.isfinite(lam_host)):
            return fallback()
    counts = []
    for i in range(n_flat):
        if i >= flat_real or widths_flat[i] == 0:
            counts.append(0)
            continue
        row = lam_host[i]
        scale = float(np.max(np.abs(row)))
        above = int(np.count_nonzero(row > rcond * scale)) if scale > 0.0 else 0
        c = min(widths_flat[i], above)
        c = _close_hermitian_cut(row, c, multiplet_tol)
        if use_subspace and c >= ell:
            return fallback()
        counts.append(int(c))
    largest = max(counts) if counts else 0
    extent = int(column_extent(largest))
    if min_extent is not None:
        extent = max(extent, int(min_extent))
    if extent < largest or extent < 1 or extent % int(mesh.shape["y"]):
        return fallback()
    from common.collectives import device_put_process_local
    selector = _rsvd_select_batch_columns(mesh, extent, 3)
    if use_subspace or k == 1:
        counts_dev = device_put_process_local(np.asarray(counts, dtype=np.int64), rep_sh)
        q_out = selector(v_slabs[0], counts_dev)
        if matrix.ndim == 4:
            leading_local = (leading[0] // ndev, *leading[1:])
            q_out = _unflatten_batch_leading(mesh, leading_local)(q_out)
    else:
        sel_slabs = []
        for s in range(k):
            counts_s = device_put_process_local(np.asarray(counts[s::k], dtype=np.int64), rep_sh)
            sel_slabs.append(selector(v_slabs[s], counts_s))
            v_slabs[s] = None
        leading_local = (leading[0] // ndev, *leading[1:])
        q_out = _join_batch_slabs(mesh, leading_local, matrix.ndim)(*sel_slabs)
    if matrix.ndim == 4:
        s0, s1 = leading
        spectra = tuple(
            tuple(np.array(lam_host[i * s1 + j, :counts[i * s1 + j]], dtype=np.float64, copy=True)
                  for j in range(s1))
            for i in range(s0)
        )
    else:
        spectra = tuple(
            np.array(lam_host[i, :counts[i]], dtype=np.float64, copy=True)
            for i in range(n_flat)
        )
    return q_out, spectra


def infinity_directions(kernels, m1, width, **kwargs):
    """Leading directions of the exact moment M1, read from its Hermitian part.

    M1 is Hermitian (chi(conj z)^H = chi(z)). The Dyson chain that forms it
    from Hermitian bare moments and Coulomb roots (each anti-Hermitian at
    <= 4e-16 of its max) leaves an anti-Hermitian rounding part of 2.5e-13 to
    1.0e-12 of max|M1| at n = 3328 (CrI3 24x24, 61 parents), inside the checked
    eigh's round-off tolerance (``distrib_la.roundoff_tol``, 4.7e-11 there) but
    not zero. The selection therefore reads Herm M1, as the
    imaginary supports read -Herm W; the bare moments are checked Hermitian
    where they are produced (GATE response_moment_hermiticity). The local and
    batch-reshard eighs symmetrize their input, so their spectra and vectors
    are unchanged bit for bit; the moment actions keep M1 as stored.
    """
    ce = kwargs.get("column_extent")
    min_ext = int(ce(int(width))) if ce is not None and isinstance(width, (int, np.integer)) else None
    return leading_response_directions(
        m1, width, herm_sign=1.0, _herm_fallback=kernels.hermitian, min_extent=min_ext, **kwargs)


def _role_entries(recipe):
    """Fitted (sample id, role label) pairs in fit order, labelled as the receipts name them."""
    from gw.tangential_recipe import ROLE_CODES
    names = {code: name for name, code in ROLE_CODES.items()}
    entries = [(int(sample), names[int(role)] + f":{i}")
               for i, (sample, role, held) in enumerate(zip(recipe["distinct_id"], recipe["role"], recipe["held"]))
               if not held]
    entries = [(sid, label) for sid in (int(i) for i in recipe["fit_ids"])
               for sample, label in entries if sample == sid]
    if any(label.split(":", 1)[0] not in ("line", "imaginary") for _, label in entries):
        raise ValueError("GATE tangential_role: got: a fitted role other than line or imaginary; want: line or imaginary fitted role; why: unknown tangent semantics")
    return entries


#: Minimum matrix size and power iterations for deterministic block subspace
#: iteration (randomized SVD) in line-direction selection. Replaces full
#: O(N_mu^3) dense eigh(W^H W) with O(N_mu^2 r) batched GEMMs + tall-skinny QR
#: + tiny r x r SVD whenever the oversampled target rank is well below N_mu/2.
_RSVD_MIN_N = 64
_RSVD_POWER_STEPS = 6
_RSVD_EXTRA_CHUNK = 4
_RSVD_MAX_EXTRA_ROUNDS = 6
_RSVD_RESIDUAL_TOL = 1e-13
#: The same where W is complex symmetric: the port of conj z is then conj(Q) itself, not W Q, whose span equals
#: conj(Q)'s only for converged vectors, and the pencil holds W exactly on whatever Q it is given.
_RSVD_SYMMETRIC_RESIDUAL_TOL = 1e-8
_RSVD_SEED = 20261203


def _rsvd_oversampled_rank(
    n: int, cap: int | None, *, mesh=None, face_mode: bool = False,
) -> int | None:
    """Block Krylov oversampled probe width ``ell = min(n//2 - 1, max(cap + 32, 2*cap))``.

    Returns ``None`` when ``n < _RSVD_MIN_N``, ``cap < 1``, or ``cap + 32 >= n // 2``
    (exact dense SVD is cheaper or cleaner than randomized projection).
    """
    if cap is None:
        return None
    n = int(n)
    cap = int(cap)
    if n < _RSVD_MIN_N or cap < 1 or cap + 32 >= n // 2:
        return None
    ell = min(n // 2 - 1, max(cap + 32, 2 * cap))
    if face_mode:
        if mesh is None:
            raise ValueError("mesh is required when face_mode=True")
        step = math.lcm(int(mesh.shape["x"]), int(mesh.shape["y"]))
        ell_up = -(-ell // step) * step
        ell = ell_up if ell_up < n // 2 else ((n // 2 - 1) // step) * step
        if ell < cap + 32 or ell >= n // 2:
            return None
    return int(ell)


def _rsvd_cert_width(ell: int) -> int:
    """Upper bound on the requested cap implied by ``ell`` (covers both 1.5x and 2x oversampling)."""
    ell = int(ell)
    if ell > 32:
        return max(1, min(ell - 32, (2 * ell + 1) // 3))
    return max(1, min(ell - 1, (2 * ell + 1) // 3))


def _close_rsvd_cut(row, count, multiplet_tol):
    """Expand ``count`` over any degenerate boundary multiplet (matches distrib_la.polar)."""
    n = len(row)
    while 0 < count < n and (row[count - 1] - row[count]) <= multiplet_tol * row[count - 1]:
        count += 1
    return count


def _rsvd_max_extra(n: int, ell: int) -> int:
    """FLOP-breakeven cap on extra rSVD block-Krylov rounds."""
    return max(4, min(
        _RSVD_MAX_EXTRA_ROUNDS,
        int(math.ceil(2.0 * float(n) / max(1.0, float(ell)) / float(_RSVD_EXTRA_CHUNK))),
    ))


def _rsvd_cert_floor_for_tau(tau: float | None) -> float:
    """Residual certification floor ``0.5 * tau`` clamped to ``[1e-12, 0.25]``."""
    if tau is None:
        return 1e-4
    t = float(tau)
    if not math.isfinite(t):
        return 1e-4
    return float(min(0.25, max(1e-12, 0.5 * t)))


def _rsvd_certify_residuals(
    s_cur,
    res_col,
    *,
    n: int,
    ell: int,
    k_cert: int,
    live=None,
    roundoff_floor: float = 0.0,
    cert_floor: float = 1e-4,
    residual_tol: float = _RSVD_RESIDUAL_TOL,
):
    """Per-row rSVD right-singular residual certification for Takagi closure.

    Certifies ``||W^H u_j - s_j v_j||_2 <= residual_tol * max(s_j, s_floor) + roundoff_floor * s_max``
    across every mode above ``cert_floor * s_max`` (plus ``idx == 0``) AND one explicit
    guard column past the last mode above ``cert_floor * s_max`` (capped at ``guard_end``
    covering the cap, boundary multiplet, and Takagi closure guard).
    Returns ``(ok, worst_ratio, rho)``.
    """
    del n
    tiny = float(np.finfo(np.float64).tiny)
    cf = jnp.asarray(cert_floor, dtype=jnp.float64)
    idx = jnp.arange(ell, dtype=jnp.int32)[None, :]
    kc_idx = jnp.clip(jnp.asarray(k_cert, dtype=jnp.int32) - jnp.int32(1), jnp.int32(0), jnp.int32(ell - 1))
    s_max = jnp.max(s_cur, axis=-1, keepdims=True)
    ref_s = jax.lax.dynamic_index_in_dim(s_cur, kc_idx, axis=-1, keepdims=True)
    near_cut = (idx >= kc_idx) & (
        jnp.abs(s_cur - ref_s) <= 1e-3 * jnp.maximum(ref_s, s_cur)
    )
    last_mult = jnp.max(jnp.where(near_cut, idx, kc_idx), axis=-1, keepdims=True)
    guard_end = jnp.minimum(jnp.int32(ell - 1), last_mult + jnp.int32(1))
    above_cf = (idx <= guard_end) & ((s_cur > cf * s_max) | (idx == jnp.int32(0)))
    last_cf = jnp.max(jnp.where(above_cf, idx, jnp.int32(0)), axis=-1, keepdims=True)
    cf_guard = jnp.minimum(guard_end, last_cf + jnp.int32(1))
    req = (idx <= guard_end) & (above_cf | (idx == cf_guard))
    s_floor = jnp.maximum(jnp.minimum(1e-5, 0.1 * cf) * s_max, tiny)
    tol_col = jnp.maximum(
        float(residual_tol) * jnp.maximum(s_cur, s_floor) + float(roundoff_floor) * s_max,
        tiny,
    )
    worst_ratio = jnp.max(jnp.where(req, res_col / tol_col, 0.0), axis=-1)
    ok = (s_max[:, 0] <= 0.0) | (jnp.isfinite(worst_ratio) & (worst_ratio <= 1.0))
    if live is not None:
        ok = (~live) | ok
    s_edge = s_cur[:, ell - 1]
    bad_req = req & (~(res_col <= tol_col))
    s_bad_min = jnp.min(jnp.where(bad_req, s_cur, jnp.inf), axis=-1)
    s_req_min = jnp.min(jnp.where(req, s_cur, jnp.inf), axis=-1)
    s_rate_min = jnp.where(jnp.isfinite(s_bad_min), s_bad_min, s_req_min)
    rho = jnp.where(
        jnp.isfinite(s_rate_min) & (s_rate_min > 0.0),
        jnp.minimum((s_edge / jnp.maximum(s_rate_min, tiny)) ** 2, 1.0),
        0.0,
    )
    return ok, worst_ratio, rho


def _guard_dilation_zero_rows(dil, r_u):
    """Put norm-preserving distinct negative sentinels on exact-zero rows of ``dil``.

    Jordan-Wielandt dilations ``[[0, R], [R^H, 0]]`` acquire exact-zero rows when
    the probe subspace is rank-deficient. Placing distinct sentinels in
    ``[-0.75 * scale, -0.25 * scale]`` with ``scale = max(row_l2, col_l2) <= ||R||_2``
    eliminates zero blocks without inflating ``||dil||_2`` (so ``checked_local_eigh``
    preserves machine-precision residuals on the positive singular modes while
    retaining Hermitian checks and GPU Jacobi retry).
    """
    dead = jnp.all(dil == 0, axis=-1)
    row_l2 = jnp.max(jnp.linalg.norm(r_u, axis=-1), axis=-1)
    col_l2 = jnp.max(jnp.linalg.norm(r_u, axis=-2), axis=-1)
    scale = jnp.maximum(row_l2, col_l2)
    scale = jnp.where(scale > 0.0, scale, 1.0)
    n2 = dil.shape[-1]
    sent = -scale[:, None] * (0.25 + 0.5 * jnp.arange(n2, dtype=jnp.float64)[None, :] / n2)
    idx = jnp.arange(n2)
    return dil.at[:, idx, idx].set(jnp.where(dead, sent, 0.0).astype(dil.dtype))


def _rsvd_need_more(
    ok,
    worst_ratio,
    rho,
    rnd,
    max_extra: int,
    step_deg: int | None = None,
    *,
    krylov: bool = True,
):
    """True when another Krylov/subspace round can plausibly certify at least one unconverged row."""
    rem_rounds = jnp.maximum(0, max_extra - rnd).astype(jnp.float64)
    rho_c = jnp.clip(rho, 1e-30, 1.0)
    if krylov:
        # Chebyshev contraction per Krylov degree in W^H W: (1 - sqrt(1 - rho)) / sqrt(rho).
        cheb_step = (1.0 - jnp.sqrt(jnp.maximum(0.0, 1.0 - rho_c))) / jnp.sqrt(rho_c)
        deg = float(2 * _RSVD_EXTRA_CHUNK - 1) if step_deg is None else float(max(1, int(step_deg)))
        contraction = jnp.power(jnp.maximum(cheb_step, 1e-30), rem_rounds * deg)
    else:
        # Plain power iteration contracts by rho per W^H W step (_RSVD_EXTRA_CHUNK steps/round).
        steps = float(_RSVD_EXTRA_CHUNK) if step_deg is None else float(max(1, int(step_deg)))
        contraction = jnp.power(jnp.maximum(rho, 1e-30), rem_rounds * steps)
    can_reach = (~ok) & (rho < 0.99) & (
        jnp.isfinite(worst_ratio)
        & (worst_ratio * contraction <= 100.0)
    )
    return jnp.any(can_reach) & (rnd < max_extra)


class _BoundRsvdKernel:
    """Thin per-``(k_cert, cert_floor)`` wrapper binding traced scalars onto one shared core JIT."""

    __slots__ = (
        "_core", "_mesh", "_rep", "_k_cert_np", "_cert_floor_np", "_warm_factory", "__weakref__",
    )

    def __init__(self, core, mesh, k_cert: int, cert_floor: float, *, warm_factory=None):
        self._core = core
        self._mesh = mesh
        self._rep = NamedSharding(mesh, P())
        self._k_cert_np = np.int32(int(k_cert))
        self._cert_floor_np = np.float64(float(cert_floor))
        self._warm_factory = warm_factory

    def _bound_scalars(self):
        return (
            device_put_process_local_cached(self._k_cert_np, self._rep),
            device_put_process_local_cached(self._cert_floor_np, self._rep),
        )

    def __call__(self, *args):
        return self._core(*args, *self._bound_scalars())

    def call_warm(self, w, v_seed):
        """Invoke the lazily cached warm-started variant of this kernel on ``(w, v_seed)``."""
        if self._warm_factory is None:
            return self(w)
        return self._warm_factory()(w, v_seed, *self._bound_scalars())

    def lower(self, *args):
        kc_spec = jax.ShapeDtypeStruct((), jnp.int32, sharding=self._rep)
        cf_spec = jax.ShapeDtypeStruct((), jnp.float64, sharding=self._rep)
        raw_low = self._core.lower(*args, kc_spec, cf_spec)
        kernel = self

        class _BoundCompiled:
            __slots__ = ("_compiled",)

            def __init__(self, compiled):
                self._compiled = compiled

            def __call__(self, *call_args):
                return self._compiled(*call_args, *kernel._bound_scalars())

            def __getattr__(self, name: str):
                return getattr(self._compiled, name)

        class _BoundLowered:
            __slots__ = ("_lowered",)

            def __init__(self, lowered):
                self._lowered = lowered

            def compile(self, *c_args, **c_kwargs):
                return _BoundCompiled(self._lowered.compile(*c_args, **c_kwargs))

            def __getattr__(self, name: str):
                return getattr(self._lowered, name)

        return _BoundLowered(raw_low)

    def __getattr__(self, name: str):
        if name == "_get_fallback_kernel":
            fb_getter = getattr(self._core, "_get_fallback_kernel", None)
            if fb_getter is None:
                raise AttributeError(name)

            def _get_bound_fallback():
                fb_core = fb_getter()

                def _fb_bound(w, s_all, v_cur, skip_all):
                    return fb_core(w, s_all, v_cur, skip_all, *self._bound_scalars())

                return _fb_bound

            return _get_bound_fallback
        return getattr(self._core, name)


def _rsvd_kernel_cache(maxsize: int = 32, *, supports_symmetric: bool = False):
    """Normalize ``(mesh, n, ell, n_power, k_cert, cert_floor[, symmetric_complex])`` onto shared core JITs."""
    def _decorate(fn):
        core_cached = lru_cache(maxsize=maxsize)(fn)

        if supports_symmetric:
            @lru_cache(maxsize=maxsize * 4)
            def _bound_cached(
                mesh,
                n: int,
                ell: int,
                n_power: int,
                k_cert: int,
                cert_floor: float,
                symmetric_complex: bool,
            ):
                core = core_cached(
                    mesh, n, ell, n_power, symmetric_complex=symmetric_complex, warm_init=False,
                )
                return _BoundRsvdKernel(
                    core, mesh, k_cert, cert_floor,
                    warm_factory=lambda: core_cached(
                        mesh, n, ell, n_power, symmetric_complex=symmetric_complex, warm_init=True,
                    ),
                )

            @wraps(fn)
            def _wrapped(
                mesh,
                n: int,
                ell: int,
                n_power: int = _RSVD_POWER_STEPS,
                k_cert: int | None = None,
                cert_floor: float = 1e-4,
                symmetric_complex: bool = False,
            ):
                ell_i = int(ell)
                kc = _rsvd_cert_width(ell_i) if k_cert is None else max(1, min(int(k_cert), ell_i - 1))
                return _bound_cached(
                    mesh, int(n), ell_i, int(n_power), kc, float(cert_floor), bool(symmetric_complex),
                )
        else:
            @lru_cache(maxsize=maxsize * 4)
            def _bound_cached(
                mesh,
                n: int,
                ell: int,
                n_power: int,
                k_cert: int,
                cert_floor: float,
            ):
                core = core_cached(mesh, n, ell, n_power)
                return _BoundRsvdKernel(core, mesh, k_cert, cert_floor)

            @wraps(fn)
            def _wrapped(
                mesh,
                n: int,
                ell: int,
                n_power: int = _RSVD_POWER_STEPS,
                k_cert: int | None = None,
                cert_floor: float = 1e-4,
            ):
                ell_i = int(ell)
                kc = _rsvd_cert_width(ell_i) if k_cert is None else max(1, min(int(k_cert), ell_i - 1))
                return _bound_cached(mesh, int(n), ell_i, int(n_power), kc, float(cert_floor))

        def _cache_clear():
            _bound_cached.cache_clear()
            core_cached.cache_clear()

        _wrapped.cache_clear = _cache_clear
        _wrapped.cache_info = _bound_cached.cache_info
        _wrapped._core_cache_info = core_cached.cache_info
        return _wrapped

    return _decorate


def _rsvd_batch_dilate_local(
    w_eff, wh_eff, v_cand, row_mask, ell: int, eye2, sqrt2, *,
    n: int, k_cert: int, roundoff_floor: float, cert_floor: float,
):
    """Rank-local Jordan-Wielandt dilation with residual certification on a refined subspace."""
    local_b = int(w_eff.shape[0])
    q_u, r_u = distrib_la.batched_chol_qr2(jnp.matmul(w_eff, v_cand), return_r=True)
    dil = jnp.zeros((local_b, 2 * ell, 2 * ell), dtype=jnp.complex128)
    dil = dil.at[:, :ell, ell:].set(r_u)
    dil = dil.at[:, ell:, :ell].set(jnp.conj(jnp.swapaxes(r_u, -1, -2)))
    dil = _guard_dilation_zero_rows(dil, r_u)
    dil = jnp.where(row_mask[:, None, None], dil, eye2[None])
    w_d, evec_d = distrib_la.checked_local_eigh(dil)
    w_d_top = w_d[:, ::-1][:, :ell]
    pos_mode = w_d_top > 0.0
    s_cur = jnp.where(row_mask[:, None] & pos_mode, w_d_top, 0.0)
    top_d = jnp.where(pos_mode[:, None, :], sqrt2 * evec_d[:, :, ::-1][:, :, :ell], 0.0)
    u_rot = jnp.matmul(q_u, top_d[:, :ell, :])
    wh_u = jnp.matmul(wh_eff, u_rot)
    v_rot = jnp.matmul(v_cand, top_d[:, ell:, :])
    res_col = jnp.linalg.norm(wh_u - v_rot * s_cur[:, None, :], axis=-2)
    ok_res, _, _ = _rsvd_certify_residuals(
        s_cur, res_col, n=n, ell=ell, k_cert=k_cert, live=row_mask,
        roundoff_floor=roundoff_floor, cert_floor=cert_floor,
    )
    eigh_fin = (
        jnp.all(jnp.isfinite(w_d), axis=-1)
        & jnp.all(jnp.isfinite(evec_d), axis=(-2, -1))
        & jnp.all(jnp.isfinite(s_cur), axis=-1)
        & jnp.all(jnp.isfinite(v_rot), axis=(-2, -1))
    )
    ok_fb = ok_res & ((~row_mask) | eigh_fin)
    s_cur = jnp.where(row_mask[:, None], jnp.where(ok_fb[:, None], s_cur, jnp.nan), 0.0)
    return s_cur, v_rot, ok_fb


@_rsvd_kernel_cache(maxsize=32)
def _rsvd_batch_kernel_impl(
    mesh,
    n: int,
    ell: int,
    n_power: int = _RSVD_POWER_STEPS,
    k_cert: int | None = None,
    cert_floor: float = 1e-4,
):
    """Self-certified rank-local block Arnoldi-Krylov iteration for batch-layout W ``[B, n, n]``.

    Builds a reorthogonalized block Krylov basis ``Q_U = [U_0, ..., U_{q-1}]`` in
    ``range(W)`` via CGS2 + CholQR2, projects ``Z = W^H Q_U`` into the small
    ``(q*ell x q*ell)`` Ritz subspace, applies a 1-step QR polish to eliminate
    ``O(eps * kappa^2)`` Gram squaring, and extracts/certifies the ``ell``
    singular triplets via a ``(2*ell x 2*ell)`` Jordan-Wielandt Hermitian dilation
    (zero ``gesvd`` and zero inlined ``n x n`` fallback ``eigh`` in the main HLO).
    Uncertified or non-finite live rows return ``NaN`` in ``s_all`` so the Python
    caller falls back cleanly (or invokes the lazy per-row fallback kernel for
    partially-converged mixed batches).
    """
    from jax import shard_map
    py = int(mesh.shape["y"])
    batch = P(("x", "y"), None, None)
    rep = NamedSharding(mesh, P())
    out_v = NamedSharding(mesh, batch)
    q_max = max(2, int(n_power) - 2)
    # Cap Krylov depth at 3 blocks (preserves <1e-13 contraction at metallic rho=0.70
    # while trimming Krylov HBM/FLOPs vs 4 blocks).
    del k_cert, cert_floor
    q_fit = max(2 if 2 * int(ell) < int(n) else 1, (3 * int(n)) // (4 * max(1, int(ell))))
    q_blocks = min(3, q_max, q_fit, max(1, int(n) // max(1, int(ell))))
    krylov_step_deg = 2 * q_blocks + 1
    max_extra = _rsvd_max_extra(n, ell)
    roundoff_floor = max(16.0, 2.0 * math.sqrt(float(n))) * float(np.finfo(np.float64).eps)

    def _local(w_loc, real_rows, k_cert_d, cert_floor_d):
        local_b = int(w_loc.shape[0])
        r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
        live = (r * local_b + jnp.arange(local_b)) < real_rows
        # W X and W^H X of the live rows. Neither W^H = conj(W^T conj(X)) nor the mask makes a copy of
        # W: with one parent per rank four copies were 52 GB at 28368 points.
        def act(x):
            return jnp.where(live[:, None, None], jnp.matmul(w_loc, x), 0.0)

        def act_h(x):
            return jnp.where(live[:, None, None], jnp.conj(jnp.einsum("bmi,bmk->bik", w_loc, jnp.conj(x))), 0.0)

        omega = jax.random.normal(
            jax.random.PRNGKey(_RSVD_SEED), (n, ell), dtype=jnp.float64
        ).astype(jnp.complex128)
        v0 = distrib_la.batched_chol_qr2(omega, return_r=False)
        v_init = jnp.broadcast_to(v0[None], (local_b, n, ell))
        eye2 = jnp.eye(2 * ell, dtype=jnp.complex128)
        m_krylov = q_blocks * ell
        eye_2m = jnp.eye(2 * m_krylov, dtype=jnp.complex128)
        sqrt2 = jnp.asarray(math.sqrt(2.0), dtype=jnp.float64)

        def _krylov_round(v_in):
            if q_blocks <= 1:
                u0 = distrib_la.batched_chol_qr2(act(v_in), return_r=False)
                return distrib_la.batched_chol_qr2(act_h(u0), return_r=False)
            w_frob = jnp.where(live, jnp.linalg.norm(w_loc, axis=(-2, -1)), 0.0)
            y_dead_tol = 1e-14 * jnp.maximum(w_frob, 1e-300)[:, None]
            u0 = distrib_la.batched_chol_qr2(act(v_in), return_r=False)
            z0 = act_h(u0)
            u_buf = jnp.zeros((local_b, n, m_krylov), dtype=jnp.complex128)
            z_buf = jnp.zeros((local_b, n, m_krylov), dtype=jnp.complex128)
            u_buf = jax.lax.dynamic_update_slice(u_buf, u0, (jnp.int32(0), jnp.int32(0), jnp.int32(0)))
            z_buf = jax.lax.dynamic_update_slice(z_buf, z0, (jnp.int32(0), jnp.int32(0), jnp.int32(0)))

            def _krylov_step(j, kcarry):
                ub, zb, z_prev = kcarry
                vj, rv = distrib_la.batched_chol_qr2(z_prev, return_r=True)
                v_live = jnp.linalg.norm(rv, axis=-1) > y_dead_tol
                vj = jnp.where(v_live[:, None, :], vj, 0.0)
                yj = act(vj)
                ub_h = jnp.conj(jnp.swapaxes(ub, -1, -2))
                # Two-pass classical Gram-Schmidt (CGS2) preserves Krylov block independence;
                # unfilled trailing columns of ub are exact zeros and contribute zero.
                yj = yj - jnp.matmul(ub, jnp.matmul(ub_h, yj))
                yj = yj - jnp.matmul(ub, jnp.matmul(ub_h, yj))
                uj, ru = distrib_la.batched_chol_qr2(yj, return_r=True)
                # Y_j = Q R = sum_k q_k r_{k,:}: rows of R with ||r_{k,:}|| <= tol (including
                # exact-zero blocks where batched_chol_qr2 returns (I, 0)) span nothing in
                # range(Y_j) and must be masked to 0 so non-orthogonal basis vectors never enter bh.
                u_live = jnp.linalg.norm(ru, axis=-1) > y_dead_tol
                uj = jnp.where(u_live[:, None, :], uj, 0.0)
                zj = act_h(uj)
                off = j * jnp.int32(ell)
                ub = jax.lax.dynamic_update_slice(ub, uj, (jnp.int32(0), jnp.int32(0), off))
                zb = jax.lax.dynamic_update_slice(zb, zj, (jnp.int32(0), jnp.int32(0), off))
                return ub, zb, zj

            _, bh, _ = jax.lax.fori_loop(
                jnp.int32(1), jnp.int32(q_blocks), _krylov_step, (u_buf, z_buf, z0)
            )
            # Extract top-ell left singular vectors of bh via QR + Jordan-Wielandt dilation on R
            # (zero bh^H bh Gram squaring, so O(eps * kappa^2) noise never corrupts small modes).
            qb, rb = distrib_la.batched_chol_qr2(bh, return_r=True)
            dil_b = jnp.zeros((local_b, 2 * m_krylov, 2 * m_krylov), dtype=jnp.complex128)
            dil_b = dil_b.at[:, :m_krylov, m_krylov:].set(rb)
            dil_b = dil_b.at[:, m_krylov:, :m_krylov].set(jnp.conj(jnp.swapaxes(rb, -1, -2)))
            dil_b = _guard_dilation_zero_rows(dil_b, rb)
            dil_b = jnp.where(live[:, None, None], dil_b, eye_2m[None])
            w_b, evec_b = distrib_la.checked_local_eigh(dil_b)
            w_b_top = w_b[:, ::-1][:, :ell]
            pos_b = w_b_top > 0.0
            u_rb = jnp.where(
                pos_b[:, None, :],
                sqrt2 * evec_b[:, :m_krylov, ::-1][:, :, :ell],
                0.0,
            )
            v_cand = distrib_la.batched_chol_qr2(jnp.matmul(qb, u_rb), return_r=False)
            # One QR polish step contracts residual tail error by an extra W^H W factor without squaring.
            u_pol = distrib_la.batched_chol_qr2(act(v_cand), return_r=False)
            return distrib_la.batched_chol_qr2(act_h(u_pol), return_r=False)

        def _extract_and_certify(v_cur, row_mask):
            q_u, r_u = distrib_la.batched_chol_qr2(act(v_cur), return_r=True)
            dil = jnp.zeros((local_b, 2 * ell, 2 * ell), dtype=jnp.complex128)
            dil = dil.at[:, :ell, ell:].set(r_u)
            dil = dil.at[:, ell:, :ell].set(jnp.conj(jnp.swapaxes(r_u, -1, -2)))
            dil = _guard_dilation_zero_rows(dil, r_u)
            dil = jnp.where(row_mask[:, None, None], dil, eye2[None])
            w_d, evec_d = distrib_la.checked_local_eigh(dil)
            w_d_top = w_d[:, ::-1][:, :ell]
            pos_mode = w_d_top > 0.0
            s_cur = jnp.where(row_mask[:, None] & pos_mode, w_d_top, 0.0)
            top_d = jnp.where(pos_mode[:, None, :], sqrt2 * evec_d[:, :, ::-1][:, :, :ell], 0.0)
            # Multiply W^H @ (Q_u @ top_u) rather than (W^H @ Q_u) @ top_u to avoid
            # O(s_0) -> O(s_j) cancellation on small singular modes; span(wh_u) ==
            # span(W^H Q_u) since top_u is unitary, so wh_u still gives a free step.
            u_rot = jnp.matmul(q_u, top_d[:, :ell, :])
            wh_u = act_h(u_rot)
            v_rot = jnp.matmul(v_cur, top_d[:, ell:, :])
            res_col = jnp.linalg.norm(wh_u - v_rot * s_cur[:, None, :], axis=-2)
            ok, worst_ratio, rho = _rsvd_certify_residuals(
                s_cur, res_col, n=n, ell=ell, k_cert=k_cert_d, live=row_mask,
                roundoff_floor=roundoff_floor, cert_floor=cert_floor_d,
            )
            eigh_fin = (
                jnp.all(jnp.isfinite(w_d), axis=-1)
                & jnp.all(jnp.isfinite(evec_d), axis=(-2, -1))
                & jnp.all(jnp.isfinite(s_cur), axis=-1)
                & jnp.all(jnp.isfinite(v_rot), axis=(-2, -1))
            )
            s_cur = jnp.where(row_mask[:, None], jnp.where(eigh_fin[:, None], s_cur, jnp.nan), 0.0)
            ok = ok & ((~row_mask) | eigh_fin)
            return wh_u, s_cur, v_rot, ok, worst_ratio, rho

        # Single Krylov-only while_loop (1 initial + up to max_extra rounds).
        # Unconverged rows signal NaN to Python instead of inlining n x n eigh in HLO.
        def _loop_cond(carry):
            _, _, _, ok_cur, ratio_cur, rho_cur, it = carry
            rnd = jnp.maximum(jnp.int32(0), it - jnp.int32(1))
            return (it == jnp.int32(0)) | _rsvd_need_more(
                ok_cur, ratio_cur, rho_cur, rnd, max_extra, step_deg=krylov_step_deg
            )

        def _loop_body(carry):
            wh_or_v, s_prev, v_prev, ok_prev, ratio_prev, rho_prev, it = carry
            v_seed = jax.lax.cond(
                it == jnp.int32(0),
                lambda x: x,
                lambda x: distrib_la.batched_chol_qr2(x, return_r=False),
                wh_or_v,
            )
            v_cand = _krylov_round(v_seed)
            wh_qc, s_c, v_r, ok_c, ratio_c, rho_c = _extract_and_certify(v_cand, live)
            # Freeze already-converged rows so later polish rounds never overwrite them.
            keep_old = ok_prev & (it > jnp.int32(0))
            return (
                jnp.where(keep_old[:, None, None], wh_or_v, wh_qc),
                jnp.where(keep_old[:, None], s_prev, s_c),
                jnp.where(keep_old[:, None, None], v_prev, v_r),
                jnp.where(keep_old, ok_prev, ok_c),
                jnp.where(keep_old, ratio_prev, ratio_c),
                jnp.where(keep_old, rho_prev, rho_c),
                it + jnp.int32(1),
            )

        init_carry = (
            v_init,
            jnp.zeros((local_b, ell), dtype=jnp.float64),
            jnp.zeros((local_b, n, ell), dtype=jnp.complex128),
            jnp.zeros((local_b,), dtype=jnp.bool_),
            jnp.zeros((local_b,), dtype=jnp.float64),
            jnp.zeros((local_b,), dtype=jnp.float64),
            jnp.int32(0),
        )
        _, s_loc, v_loc, ok_fin, _, _, _ = jax.lax.while_loop(
            _loop_cond, _loop_body, init_carry
        )

        # Signal uncertified or non-finite live rows via NaN so Python handles fallback
        # cleanly without inlining full n x n eigh into the main Krylov HLO.
        v_fin = jnp.all(jnp.isfinite(v_loc), axis=(-2, -1))
        s_loc = jnp.where(live[:, None], jnp.where(ok_fin[:, None] & v_fin[:, None], s_loc, jnp.nan), 0.0)
        v_loc = jnp.where(live[:, None, None], v_loc, 0.0)
        s_all = jax.lax.all_gather(s_loc, ("x", "y"), axis=0, tiled=True)
        return s_all, v_loc

    mapped = shard_map(_local, mesh=mesh, in_specs=(batch, P(), P(), P()),
                       out_specs=(P(), batch), check_vma=False)
    krylov_jit = jax.jit(mapped, out_shardings=(rep, out_v))

    # Separate lazy per-row exact refinement kernel compiled ONLY from Python when a
    # mixed batch has both certified and slow-decay unconverged rows (never traced
    # into krylov_jit's HLO).
    _fallback_cache: list = []

    def _get_fallback_kernel():
        if _fallback_cache:
            return _fallback_cache[0]

        def _fb_local(w_loc, s_all_in, v_cur, skip_all, k_cert_d, cert_floor_d):
            local_b = int(w_loc.shape[0])
            r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
            skip_cur = jax.lax.dynamic_slice_in_dim(skip_all, r * local_b, local_b, axis=0)
            s_cur = jax.lax.dynamic_slice_in_dim(s_all_in, r * local_b, local_b, axis=0)
            w = jnp.where(~skip_cur[:, None, None], w_loc, 0.0)
            wh = jnp.conj(jnp.swapaxes(w, -1, -2))
            eye2 = jnp.eye(2 * ell, dtype=jnp.complex128)
            sqrt2 = jnp.asarray(math.sqrt(2.0), dtype=jnp.float64)

            def _one_row(args):
                w_i, wh_i, skip_i = args

                def _keep(_):
                    return jnp.zeros((n, ell), dtype=jnp.complex128), jnp.bool_(True)

                def _solve(_):
                    gram = jnp.matmul(wh_i, w_i)
                    gram = 0.5 * (gram + jnp.conj(jnp.swapaxes(gram, -1, -2)))
                    lam_fb, evec_fb = distrib_la.checked_local_eigh(gram[None])
                    gram_fin = (
                        jnp.all(jnp.isfinite(lam_fb))
                        & jnp.all(jnp.isfinite(evec_fb))
                    )
                    v_fb0 = evec_fb[0, :, ::-1][:, :ell]
                    # Refine W^H W eigenvectors via one subspace step before dilation so
                    # O(eps * kappa^2) drops back to O(eps * kappa) and Takagi closure holds.
                    u_ref = distrib_la.batched_chol_qr2(
                        jnp.matmul(w_i, v_fb0)[None], return_r=False
                    )[0]
                    v_ref = distrib_la.batched_chol_qr2(
                        jnp.matmul(wh_i, u_ref)[None], return_r=False
                    )[0]
                    ref_fin = gram_fin & jnp.all(jnp.isfinite(v_ref))
                    return jnp.where(ref_fin, v_ref, jnp.zeros_like(v_ref)), ref_fin

                return jax.lax.cond(skip_i, _keep, _solve, None)

            v_cand, pre_fin = jax.lax.map(_one_row, (w, wh, skip_cur))
            row_mask = (~skip_cur) & pre_fin
            s_c, v_r, ok_fb = _rsvd_batch_dilate_local(
                w, wh, v_cand, row_mask, ell, eye2, sqrt2,
                n=n, k_cert=k_cert_d, roundoff_floor=roundoff_floor, cert_floor=cert_floor_d,
            )
            row_good = pre_fin & ok_fb
            s_out = jnp.where(skip_cur[:, None], s_cur, jnp.where(row_good[:, None], s_c, jnp.nan))
            v_out = jnp.where(skip_cur[:, None, None], v_cur, v_r)
            v_fin = jnp.all(jnp.isfinite(v_out), axis=(-2, -1))
            s_out = jnp.where(skip_cur[:, None] | v_fin[:, None], s_out, jnp.nan)
            s_all = jax.lax.all_gather(s_out, ("x", "y"), axis=0, tiled=True)
            return s_all, v_out

        fb_mapped = shard_map(
            _fb_local, mesh=mesh, in_specs=(batch, P(), batch, P(), P(), P()),
            out_specs=(P(), batch), check_vma=False,
        )
        fb_jit = jax.jit(fb_mapped, out_shardings=(rep, out_v))
        _fallback_cache.append(fb_jit)
        return fb_jit

    krylov_jit._get_fallback_kernel = _get_fallback_kernel
    return krylov_jit


def _rsvd_batch_kernel(
    mesh,
    n: int,
    ell: int,
    n_power: int = _RSVD_POWER_STEPS,
    *,
    cap: int | None = None,
    tau: float | None = None,
    multiplet_tol: float = 1e-6,
):
    del multiplet_tol
    k_cert = None if cap is None else max(1, min(int(cap), int(ell) - 1))
    cf = _rsvd_cert_floor_for_tau(tau)
    return _rsvd_batch_kernel_impl(mesh, int(n), int(ell), int(n_power), k_cert=k_cert, cert_floor=cf)


@lru_cache(maxsize=32)
def _rsvd_select_batch_columns(mesh, extent: int, ndim: int = 3):
    """Slice/pad batch-layout vectors ``[B,(S,)n,ell]`` to ``[B,(S,)n,extent]``."""
    from jax import shard_map
    py = int(mesh.shape["y"])
    batch = P(("x", "y"), *((None,) * (int(ndim) - 1)))

    def _local(v_loc, counts_all):
        lead = v_loc.shape[:-2]
        local_b = int(math.prod(lead))
        r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
        c_loc = jax.lax.dynamic_slice_in_dim(counts_all, r * local_b, local_b, axis=0).reshape(lead)
        ell = int(v_loc.shape[-1])
        if extent <= ell:
            v = v_loc[..., :extent]
        else:
            v = jnp.pad(v_loc, ((0, 0),) * (v_loc.ndim - 1) + ((0, extent - ell),))
        mask = (jnp.arange(extent, dtype=jnp.int64)[(None,) * (v_loc.ndim - 1) + (slice(None),)]
                < c_loc[..., None, None])
        return jnp.where(mask, v, 0.0)

    return jax.jit(
        shard_map(_local, mesh=mesh, in_specs=(batch, P()), out_specs=batch, check_vma=False),
        out_shardings=NamedSharding(mesh, batch))


@_rsvd_kernel_cache(maxsize=32, supports_symmetric=True)
def _rsvd_face_kernel(
    mesh,
    n: int,
    ell: int,
    n_power: int = _RSVD_POWER_STEPS,
    k_cert: int | None = None,
    cert_floor: float = 1e-4,
    *,
    symmetric_complex: bool = False,
    warm_init: bool = False,
):
    """Self-certified face-sharded block subspace iteration for ``W [b, n, n]`` at ``P(None,'x','y')``."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    del k_cert, cert_floor
    sym_cpx = bool(symmetric_complex)
    is_warm = bool(warm_init)
    m_loc, k_loc = n // px, ell // py
    rl, cl = ell // px, ell // py

    mm = lambda a, b, **kw: distrib_la.matmul(
        a, b, mesh=mesh, backend="distributed", batched_route="auto", **kw)

    _probe_fn = shard_map(
        partial(_rsvd_face_probe_local, m_loc=m_loc, k_loc=k_loc, seed=_RSVD_SEED),
        mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(None, "x", "y"), check_vma=False)
    _gather_small_fn = shard_map(
        partial(_rsvd_face_gather_small, ell=ell),
        mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False)
    _tile_small_fn = shard_map(
        partial(_rsvd_face_tile_small, rl=rl, cl=cl),
        mesh=mesh, in_specs=(P(),), out_specs=P(None, "x", "y"), check_vma=False)
    # Solve with zero-row-deflated checked_local_eigh and broadcast rank-(0,0)'s
    # eigenpairs across ("x", "y") BEFORE _tile_small so degenerate multiplets,
    # null-space blocks (rank < ell), 1-ULP SUMMA differences, or single-rank
    # Jacobi retries can never tear eigenvectors across mesh ranks.
    _eigh_r0_bcast = shard_map(
        partial(_solve_eigh_r0_bcast, px=px, py=py),
        mesh=mesh, in_specs=(P(),), out_specs=(P(), P()), check_vma=False)
    _face_finite = shard_map(
        _rsvd_face_finite_local, mesh=mesh, in_specs=(P(None, "x", "y"),),
        out_specs=P(), check_vma=False)
    _scale_face_cols_fn = shard_map(
        _rsvd_face_scale_cols, mesh=mesh, in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"), check_vma=False)
    _col_norms_face_fn = shard_map(
        _rsvd_face_col_norms, mesh=mesh, in_specs=(P(None, "x", "y"),),
        out_specs=P(), check_vma=False)
    _agree_bool = _rsvd_agree_bool_fn(mesh)
    _sym_ok_fn = (
        shard_map(
            partial(_rsvd_face_complex_sym_local, px=px, py=py),
            mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
        )
        if sym_cpx else None
    )

    def _ortho(y):
        # Shared 2D-face CholQR2 / Shifted-CholQR3 with rank-revealing eigh fallback.
        return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=True, shifted=True)

    max_extra = _rsvd_max_extra(n, ell)
    sqrt2 = jnp.asarray(math.sqrt(2.0), dtype=jnp.float64)

    def _execute(w, seed, k_cert_d, cert_floor_d):
        n_b = int(w.shape[0])

        def _subspace_half_step(k, cur):
            # k == 0 orthogonalizes the seed (omega/v_seed on it == 0, wh_q on extra rounds).
            # General path alternates W (odd k) and W^H (even k > 0); complex-symmetric
            # Takagi path (W^T = W -> W^H = W^*) applies W (k == 1) then W @ conj(cur)
            # (k >= 2) for 2*n_steps half-steps, eliminating all W^H ppermute transposes
            # while matching the exact (W^H W)^{n_steps} polynomial degree.
            def _keep(x):
                return x

            def _apply_w(x):
                return mm(w, x)

            if sym_cpx:
                def _apply_w_conj(x):
                    return mm(w, jnp.conj(x))

                branch = jnp.where(
                    k == jnp.int32(0),
                    jnp.int32(0),
                    jnp.where(k == jnp.int32(1), jnp.int32(1), jnp.int32(2)),
                )
                return _ortho(jax.lax.switch(branch, (_keep, _apply_w, _apply_w_conj), cur))

            def _apply_wh(x):
                return mm(w, x, transa="C")

            branch = jnp.where(
                k == jnp.int32(0),
                jnp.int32(0),
                jnp.where((k & jnp.int32(1)) == jnp.int32(1), jnp.int32(1), jnp.int32(2)),
            )
            return _ortho(jax.lax.switch(branch, (_keep, _apply_w, _apply_wh), cur))

        def _extract_and_certify(v_cur):
            # Jordan-Wielandt Hermitian dilation on R = Q_u^H (W V) avoids Y^H Y
            # condition-number squaring and reuses wh_q = W^H Q_u for free extra steps.
            y = mm(w, v_cur)
            q_u = _ortho(y)
            r_u = _gather_small_fn(mm(q_u, y, transa="C"))
            dil = jnp.zeros((n_b, 2 * ell, 2 * ell), dtype=jnp.complex128)
            dil = dil.at[:, :ell, ell:].set(r_u)
            dil = dil.at[:, ell:, :ell].set(jnp.conj(jnp.swapaxes(r_u, -1, -2)))
            dil = _guard_dilation_zero_rows(dil, r_u)
            w_d, evec_d = _eigh_r0_bcast(dil)
            w_d_top = w_d[:, ::-1][:, :ell]
            pos_mode = w_d_top > 0.0
            s = jnp.where(pos_mode, w_d_top, 0.0)
            # Zero out non-positive dilation modes (e.g. -s_{r-1} when rank < ell and kappa > 4)
            # before rotating Q_u / V so spurious negative modes cannot leak into res_col[rank].
            top_d = jnp.where(pos_mode[:, None, :], sqrt2 * evec_d[:, :, ::-1][:, :, :ell], 0.0)
            top_u_face = _tile_small_fn(top_d[:, :ell, :])
            top_v_face = _tile_small_fn(top_d[:, ell:, :])
            u_rot = mm(q_u, top_u_face)
            wh_u = jnp.conj(mm(w, jnp.conj(u_rot))) if sym_cpx else mm(w, u_rot, transa="C")
            v_right = mm(v_cur, top_v_face)
            v_scaled = _scale_face_cols_fn(v_right, s)
            res_col = _col_norms_face_fn(wh_u - v_scaled)
            ok, worst_ratio, rho = _rsvd_certify_residuals(
                s, res_col, n=n, ell=ell, k_cert=k_cert_d,
                roundoff_floor=max(16.0, 2.0 * math.sqrt(float(n))) * float(np.finfo(np.float64).eps),
                cert_floor=cert_floor_d,
                residual_tol=_RSVD_SYMMETRIC_RESIDUAL_TOL if sym_cpx else _RSVD_RESIDUAL_TOL,
            )
            eigh_fin = (
                jnp.all(jnp.isfinite(w_d), axis=-1)
                & jnp.all(jnp.isfinite(evec_d), axis=(-2, -1))
                & _face_finite(v_right)
            )
            ok = ok & eigh_fin
            return wh_u, s, v_right, ok, worst_ratio, rho

        # Keep full power depth on warm-started ladder jumps (ell_prev < 0.75 * ell)
        # so newly added Gaussian columns certify on Round 0 without extra dilation eighs.
        n_init_steps = max(0, int(n_power) - 1)
        n_extra_steps = max(0, _RSVD_EXTRA_CHUNK - 1)

        def _need_more(carry):
            _, _, _, ok, worst_ratio, rho, it = carry
            rnd = jnp.maximum(jnp.int32(0), it - jnp.int32(1))
            return _agree_bool(
                (it == jnp.int32(0))
                | _rsvd_need_more(ok, worst_ratio, rho, rnd, max_extra, krylov=False)
            )

        def _loop_round(carry):
            # Iteration 0 absorbs initial orthogonalization of seed and folds
            # seed ortho + power steps onto ONE traced _ortho.
            wh_or_omega, _, _, _, _, _, it = carry
            is_first = it == jnp.int32(0)
            n_steps = jnp.where(is_first, jnp.int32(n_init_steps), jnp.int32(n_extra_steps))
            n_half = jnp.int32(2) * n_steps + jnp.int32(1)
            q_next = jax.lax.fori_loop(jnp.int32(0), n_half, _subspace_half_step, wh_or_omega)
            v_next = (
                jnp.where(n_steps > jnp.int32(0), jnp.conj(q_next), q_next)
                if sym_cpx
                else q_next
            )
            wh_qc, sc, vrc, okc, ratio_c, rho_c = _extract_and_certify(v_next)
            return wh_qc, sc, vrc, okc, ratio_c, rho_c, it + jnp.int32(1)

        init_carry = (
            seed,
            jnp.zeros((n_b, ell), dtype=jnp.float64),
            jnp.zeros_like(seed),
            jnp.zeros((n_b,), dtype=jnp.bool_),
            jnp.zeros((n_b,), dtype=jnp.float64),
            jnp.zeros((n_b,), dtype=jnp.float64),
            jnp.int32(0),
        )
        _, s, v_right, ok_fin, _, _, _ = jax.lax.while_loop(
            _need_more, _loop_round, init_carry
        )
        if _sym_ok_fn is not None:
            ok_fin = ok_fin & _sym_ok_fn(w)
        ok_fin = _agree_bool(ok_fin & _face_finite(v_right))
        # Signal uncertified or non-finite rows via NaN so _randomized_right_singular_vectors falls back to exact eigh.
        s = jnp.where(ok_fin[:, None], s, jnp.nan)
        return s, v_right

    if is_warm:
        @distrib_la.cuda_lhs_jit(mesh, out_shardings=(rep, face))
        def _run_warm(w, v_seed, k_cert_d, cert_floor_d):
            return _execute(w, v_seed, k_cert_d, cert_floor_d)

        return _run_warm

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(rep, face))
    def _run(w, k_cert_d, cert_floor_d):
        return _execute(w, _probe_fn(w), k_cert_d, cert_floor_d)

    return _run


@lru_cache(maxsize=32)
def _rsvd_select_face_columns(mesh, extent: int):
    """Slice/pad face-layout right singular vectors ``[b, n, ell]`` to ``[b, n, extent]``."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    py = int(mesh.shape["y"])
    face = P(None, "x", "y")

    def _local(v_loc, counts_all):
        # v_loc is (b, n/px, ell/py) sharded on ('x','y'); gather y-columns, slice/pad, reshard.
        v_full = jax.lax.all_gather(v_loc, "y", axis=2, tiled=True)
        ell = int(v_full.shape[-1])
        if extent <= ell:
            v = v_full[:, :, :extent]
        else:
            v = jnp.pad(v_full, ((0, 0), (0, 0), (0, extent - ell)))
        mask = jnp.arange(extent, dtype=jnp.int64)[None, None, :] < counts_all[:, None, None]
        v = jnp.where(mask, v, 0.0)
        iy = jax.lax.axis_index("y")
        w_loc = extent // py
        return jax.lax.dynamic_slice_in_dim(v, iy * w_loc, w_loc, axis=2)

    return jax.jit(
        shard_map(_local, mesh=mesh, in_specs=(face, P()), out_specs=face, check_vma=False),
        out_shardings=NamedSharding(mesh, face))


def _should_use_distributed_rsvd_dilation(
    n_b: int, ell: int, *, room_bytes: float | None = None,
) -> bool:
    """True when ``(n_b, 2*ell, 2*ell)`` dilation ``eigh`` should route to distributed face ``eigh_plan.batched``."""
    two_ell = 2 * int(ell)
    if two_ell > 3072:
        return True
    dil_bytes = 16 * max(1, int(n_b)) * two_ell * two_ell
    eff_room = _resolve_rep_eigh_room(room_bytes, use_live_room=False)
    room_val = 0.0 if eff_room is None else max(0.0, float(eff_room))
    rep_ws = 10 * dil_bytes
    if two_ell > 2048 and rep_ws > int(0.15 * room_val):
        return True
    thresh = max(64 << 20, int(0.15 * room_val))
    return rep_ws > thresh


#: Maximum subspace width ``ell`` routed through ``distrib_la.face_chol_qr2``
#: row-slab sCholQR3 in ``_rsvd_face_distributed`` (matches ``face_chol_qr2``'s
#: 4 GiB replicated Gram ceiling: at ``b=1, complex128, ell=6144``, ``5*16*ell^2``
#: is 3.02 GB <= 4 GiB and avoids 4 distributed ``eigh`` calls per power step).
_RSVD_FACE_CHOL_MAX_ELL = 6144
_RSVD_FACE_CHOL_GRAM_MAX_BYTES = 4 << 30


def _should_use_rsvd_face_chol_ortho(
    mesh, n_b: int, ell: int, itemsize: int, eff_room: float | None,
) -> bool:
    """True when ``_rsvd_face_distributed`` should use O(1/P) row-slab ``face_chol_qr2``."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py or int(ell) > _RSVD_FACE_CHOL_MAX_ELL:
        return False
    rep_gram_ws = 6 * int(itemsize) * max(1, int(n_b)) * int(ell) * int(ell)
    if eff_room is None:
        gram_cap = _RSVD_FACE_CHOL_GRAM_MAX_BYTES
    else:
        gram_cap = min(
            _RSVD_FACE_CHOL_GRAM_MAX_BYTES,
            max(64 << 20, int(0.15 * float(eff_room))),
        )
    return rep_gram_ws <= gram_cap


@lru_cache(maxsize=32)
def _rsvd_face_warm_seed(mesh, n: int, ell_prev: int, ell: int):
    """Extend a converged rung ``v_prev [b, n, ell_prev]`` to ``[b, n, ell]`` on ``P(None,'x','y')`` with zero cross-rank copies."""
    from jax import shard_map
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    face = NamedSharding(mesh, P(None, "x", "y"))
    m_loc = int(n) // px
    k_prev_loc = int(ell_prev) // py
    k_extra_loc = (int(ell) - int(ell_prev)) // py
    inv_sqrt_n = float(1.0 / math.sqrt(max(1, int(n))))

    def _warm_local(v_prev_loc):
        b = int(v_prev_loc.shape[0])
        ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
        base_key = jax.random.fold_in(
            jax.random.fold_in(
                jax.random.fold_in(jax.random.PRNGKey(_RSVD_SEED), jnp.int32(ell)),
                ix,
            ),
            iy,
        )
        rand_all = (
            jax.random.normal(base_key, (m_loc, k_prev_loc + k_extra_loc), dtype=jnp.float64)
            * inv_sqrt_n
        ).astype(jnp.complex128)
        rand_prev = jnp.broadcast_to(rand_all[None, :, :k_prev_loc], (b, m_loc, k_prev_loc))
        rand_extra = jnp.broadcast_to(rand_all[None, :, k_prev_loc:], (b, m_loc, k_extra_loc))
        col_fin = jax.lax.pmin(
            jnp.all(jnp.isfinite(v_prev_loc), axis=-2).astype(jnp.int32),
            "x",
        ).astype(jnp.bool_)
        v_safe = jnp.where(jnp.isfinite(v_prev_loc), v_prev_loc, 0.0)
        col_sq = ordered_psum(jnp.sum(jnp.real(v_safe * jnp.conj(v_safe)), axis=-2), "x")
        col_ok = col_fin & (col_sq > 1e-12)
        inv_norm = jnp.where(col_ok, 1.0 / jnp.sqrt(jnp.where(col_ok, col_sq, 1.0)), 0.0)
        v_clean = jnp.where(col_ok[:, None, :], v_safe * inv_norm[:, None, :], rand_prev)
        # Each y-rank keeps its local ell_prev/py columns and appends (ell - ell_prev)/py
        # independent Gaussian columns: span-identical to [v_prev, omega_extra], 0 collectives.
        return jnp.concatenate([v_clean, rand_extra], axis=-1)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def _extend(v_prev):
        return shard_map(
            _warm_local, mesh=mesh, in_specs=(P(None, "x", "y"),),
            out_specs=P(None, "x", "y"), check_vma=False)(v_prev)

    return _extend


@lru_cache(maxsize=8)
def _rsvd_face_dist_mesh_ops(mesh):
    """Mesh-scoped compiled SUMMA/bool/symmetry primitives shared across distributed rSVD rungs."""
    from jax import shard_map
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    mm = lambda a, b, **kw: distrib_la.matmul(
        a, b, mesh=mesh, backend="distributed", batched_route="auto", **kw)
    agree_pmin = _rsvd_agree_bool_fn(mesh)
    sym_ok_map = shard_map(
        partial(_rsvd_face_complex_sym_local, px=px, py=py),
        mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
    )

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def mm_fn(a, b):
        return mm(a, b)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def mm_ct_fn(a, b):
        return mm(a, b, transa="C")

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def mm_conj_b_fn(w, x):
        return mm(w, jnp.conj(x))

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def conj_face_fn(x):
        return jnp.conj(x)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=rep)
    def bool_and_fn(a, b):
        return jnp.logical_and(a, b)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=rep)
    def bool_agree_fn(a):
        return agree_pmin(a)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=rep)
    def sym_ok_fn(w):
        return sym_ok_map(w)

    return mm_fn, mm_ct_fn, mm_conj_b_fn, conj_face_fn, bool_and_fn, bool_agree_fn, sym_ok_fn


@lru_cache(maxsize=32)
def _rsvd_face_dist_helpers(
    mesh, n: int, ell: int, k_cert: int | None = None, cert_floor: float = 1e-4,
    symmetric_complex: bool = False,
):
    """Cached face-sharded building blocks for large-``ell`` distributed rSVD (0 B replicated O(ell^2))."""
    from jax import shard_map
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    m_loc, k_loc = n // px, ell // py
    m2_loc, k2_loc = (2 * ell) // px, (2 * ell) // py
    k_cert = _rsvd_cert_width(ell) if k_cert is None else max(1, min(int(k_cert), int(ell) - 1))
    sym_cpx = bool(symmetric_complex)
    sqrt2 = jnp.asarray(math.sqrt(2.0), dtype=jnp.float64)

    mm_fn, mm_ct_fn, _, _, _, _, _ = _rsvd_face_dist_mesh_ops(mesh)
    mm = lambda a, b, **kw: distrib_la.matmul(
        a, b, mesh=mesh, backend="distributed", batched_route="auto", **kw)
    _probe_map = shard_map(
        partial(_rsvd_face_probe_local, m_loc=m_loc, k_loc=k_loc, seed=_RSVD_SEED),
        mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(None, "x", "y"), check_vma=False)
    _scale_cols_map = shard_map(
        _rsvd_face_scale_cols, mesh=mesh, in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"), check_vma=False)
    _col_norms_map = shard_map(
        _rsvd_face_col_norms, mesh=mesh, in_specs=(P(None, "x", "y"),),
        out_specs=P(), check_vma=False)
    _face_fin_map = shard_map(
        _rsvd_face_finite_local, mesh=mesh, in_specs=(P(None, "x", "y"),),
        out_specs=P(), check_vma=False)
    _agree_pmin = _rsvd_agree_bool_fn(mesh)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def probe(w):
        return _probe_map(w)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def gram_fn(y):
        g = mm(y, y, transa="C")
        return 0.5 * (g + jnp.conj(jnp.swapaxes(g, -1, -2)))

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def ortho_apply_fn(y, lam, u_face):
        scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
        keep = lam > (ell * np.finfo(np.float64).eps) * scale
        inv_rt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, lam, 1.0)), 0.0)
        return mm(y, _scale_cols_map(u_face, inv_rt))

    def _r_row_col_sq(r_loc):
        sq = jnp.real(r_loc * jnp.conj(r_loc))
        rsq_x = ordered_psum(jnp.sum(sq, axis=-1), "y")
        csq_y = ordered_psum(jnp.sum(sq, axis=-2), "x")
        rsq = jax.lax.all_gather(rsq_x, "x", axis=rsq_x.ndim - 1, tiled=True)
        csq = jax.lax.all_gather(csq_y, "y", axis=csq_y.ndim - 1, tiled=True)
        return rsq, csq

    def _guard_diag_face(dil_loc, dead_rep, sent_rep):
        ix = jax.lax.axis_index("x")
        on_diag = distrib_la.face_diagonal_mask(m2_loc, k2_loc)
        d_loc = jax.lax.dynamic_slice_in_dim(dead_rep, ix * m2_loc, m2_loc, axis=-1)
        s_loc = jax.lax.dynamic_slice_in_dim(sent_rep, ix * m2_loc, m2_loc, axis=-1)
        mask = on_diag[None, :, :] & d_loc[:, :, None]
        return jnp.where(mask, s_loc[:, :, None].astype(dil_loc.dtype), dil_loc)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def build_dil_fn(r_face):
        z = jnp.zeros_like(r_face)
        r_h = jnp.conj(jnp.swapaxes(r_face, -1, -2))
        top = jnp.concatenate([z, r_face], axis=2)
        bot = jnp.concatenate([r_h, z], axis=2)
        dil = jax.lax.with_sharding_constraint(jnp.concatenate([top, bot], axis=1), face)
        rsq, csq = shard_map(
            _r_row_col_sq, mesh=mesh, in_specs=(P(None, "x", "y"),),
            out_specs=(P(), P()), check_vma=False)(r_face)
        dead = jnp.concatenate([rsq == 0.0, csq == 0.0], axis=-1)
        scale = jnp.maximum(jnp.sqrt(jnp.max(rsq, axis=-1)), jnp.sqrt(jnp.max(csq, axis=-1)))
        scale = jnp.where(scale > 0.0, scale, 1.0)
        n2 = 2 * ell
        sent = -scale[:, None] * (0.25 + 0.5 * jnp.arange(n2, dtype=jnp.float64)[None, :] / n2)
        return shard_map(
            _guard_diag_face, mesh=mesh, in_specs=(P(None, "x", "y"), P(), P()),
            out_specs=P(None, "x", "y"), check_vma=False)(dil, dead, sent)

    def _mask_face_cols(v_face, mask_rep):
        iy = jax.lax.axis_index("y")
        m_loc = jax.lax.dynamic_slice_in_dim(mask_rep, iy * k_loc, k_loc, axis=-1)
        return jnp.where(m_loc[:, None, :], v_face, 0.0)

    _mask_cols_map = shard_map(
        _mask_face_cols, mesh=mesh, in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"), check_vma=False)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(rep, face, face, rep, rep, rep))
    def finish_dil_fn(w, q_u, v_cur, w_d, evec_d_face):
        w_d_top = w_d[:, ::-1][:, :ell]
        pos_mode = w_d_top > 0.0
        s = jnp.where(pos_mode, w_d_top, 0.0)
        # Zero non-positive dilation modes (-s_{r-1} when rank < ell, kappa > 4) before rotating.
        top_u_raw = jax.lax.with_sharding_constraint(
            sqrt2 * evec_d_face[:, :ell, ::-1][:, :, :ell], face
        )
        top_v_raw = jax.lax.with_sharding_constraint(
            sqrt2 * evec_d_face[:, ell:, ::-1][:, :, :ell], face
        )
        top_u_face = _mask_cols_map(top_u_raw, pos_mode)
        top_v_face = _mask_cols_map(top_v_raw, pos_mode)
        u_rot = mm(q_u, top_u_face)
        wh_u = jnp.conj(mm(w, jnp.conj(u_rot))) if sym_cpx else mm(w, u_rot, transa="C")
        v_right = mm(v_cur, top_v_face)
        v_scaled = _scale_cols_map(v_right, s)
        res_col = _col_norms_map(wh_u - v_scaled)
        ok, worst_ratio, rho = _rsvd_certify_residuals(
            s, res_col, n=n, ell=ell, k_cert=k_cert,
            roundoff_floor=max(16.0, 2.0 * math.sqrt(float(n))) * float(np.finfo(np.float64).eps),
            cert_floor=cert_floor,
            residual_tol=_RSVD_SYMMETRIC_RESIDUAL_TOL if sym_cpx else _RSVD_RESIDUAL_TOL,
        )
        ok = ok & jnp.all(jnp.isfinite(w_d), axis=-1) & _face_fin_map(evec_d_face) & _face_fin_map(v_right)
        return s, wh_u, v_right, ok, worst_ratio, rho

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(rep, face))
    def finalize_fn(s, vr, ok):
        def _agree_and_bcast(s_loc, c_loc):
            ok_loc = jax.lax.pmin(c_loc, ("x", "y"))
            if px * py == 1:
                return s_loc, ok_loc
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            # Broadcast rank-(0,0)'s singular values across ("x","y") so host-side
            # rung acceptance, multiplet closure, and extent cannot diverge.
            s_b = jax.lax.psum(jnp.where(is_r0, s_loc, jnp.zeros_like(s_loc)), ("x", "y"))  # exact-reduce: rank-(0,0) singular-value broadcast
            return s_b, ok_loc

        s_b, ok_ag = shard_map(
            _agree_and_bcast,
            mesh=mesh, in_specs=(P(), P()), out_specs=(P(), P()), check_vma=False,
        )(s, ok.astype(jnp.int32))
        s_out = jnp.where(ok_ag.astype(jnp.bool_)[:, None], s_b, jnp.nan)
        return s_out, vr

    max_extra = _rsvd_max_extra(n, ell)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=rep)
    def need_more_fn(ok, worst_ratio, rho, rnd):
        return _agree_pmin(_rsvd_need_more(
            ok, worst_ratio, rho, rnd, max_extra, krylov=False,
        ))

    return (
        probe, mm_fn, mm_ct_fn, gram_fn, ortho_apply_fn,
        build_dil_fn, finish_dil_fn, finalize_fn, need_more_fn,
    )


@lru_cache(maxsize=32)
def _rsvd_face_dist_extras(mesh, n: int = 0, ell: int = 0):
    """Cached Takagi/consensus helpers for distributed rSVD (reuses shared ``mm_ct_fn`` for R projection)."""
    del n, ell
    _, _, mm_conj_b_fn, conj_face_fn, bool_and_fn, bool_agree_fn, _ = _rsvd_face_dist_mesh_ops(mesh)
    return mm_conj_b_fn, conj_face_fn, bool_and_fn, bool_agree_fn


@lru_cache(maxsize=32)
def _rsvd_face_chol_ortho(mesh, n: int, ell: int):
    """Cached 2D-face CholQR2 / sCholQR3 orthonormalizer for distributed rSVD (0 local eigh)."""
    del n, ell
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    agree_pmin = _rsvd_agree_bool_fn(mesh)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _chol_ortho(y):
        q_out, ok_k = distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=False, return_ok=True, shifted=True,
        )
        return q_out, agree_pmin(ok_k)

    return _chol_ortho


def _rsvd_face_distributed(
    w,
    mesh,
    n: int,
    ell: int,
    *,
    eigh_plan,
    n_power: int = _RSVD_POWER_STEPS,
    k_cert: int | None = None,
    cert_floor: float = 1e-4,
    symmetric_complex: bool = False,
    v_init=None,
    rounds=None,
    row: int = 0,
):
    """Distributed face-sharded rSVD using fast sCholQR3 orthonormalization and distributed dilation ``eigh``.

    When ``symmetric_complex=True`` (strictly gated on TRS-even TRIM ``q = -q`` where
    ``W^T = W`` and hence ``W^H = W^*``), runs ``2 * n_steps`` single-``W`` Takagi
    subspace steps (``Y = W V``, ``Q = ortho(Y)``, ``Y_k = W conj(Q)``, final
    ``V = conj(Q)``) and ``wh_u = conj(mm(w, conj(u_rot)))`` — matching the exact
    ``(W^H W)^{n_steps}`` polynomial degree and convergence rate of two-sided rSVD
    while eliminating 100% of ``W^H`` ``ppermute`` transposes (zero ``mm_ct_fn``
    calls on ``W``).  When ``v_init`` carries a previous adaptive ladder rung
    (``ell_prev <= ell``), extends it locally with zero cross-rank copies, halving
    ``n_init_steps`` only when ``ell_prev >= int(0.75 * ell)`` so brand-new ladder
    columns are never starved.  If ``face_chol_qr2`` reports ill-conditioning or
    rank deficiency on any step, recovers that exact panel in place via
    ``_ortho_eigh_dist`` without discarding prior ``W @ V`` GEMMs and latches
    ``chol_active = False`` for the remainder of the rung.

    ``rounds[row]`` counts the further rounds the matrix before needed (:class:`LineSelection`: one
    frequency before) and is updated. Their steps come before the first check: the same products, without
    the eigenproblem of side ``2 ell`` that each check in between solves on one device. With 20,000
    centroids the first check missed the tolerance 500 times over at every frequency, the second met it.
    """
    sym_cpx = bool(symmetric_complex)
    n_i, ell_i = int(n), int(ell)
    (
        probe, mm_fn, mm_ct_fn, gram_fn, ortho_apply_fn,
        build_dil_fn, finish_dil_fn, finalize_fn, need_more_fn,
    ) = _rsvd_face_dist_helpers(
        mesh, n_i, ell_i, k_cert=k_cert, cert_floor=cert_floor,
        symmetric_complex=sym_cpx,
    )
    mm_conj_b_fn, conj_face_fn, bool_and_fn, _ = (
        _rsvd_face_dist_extras(mesh, n_i, ell_i)
    )
    sym_ok_fn = _rsvd_face_dist_mesh_ops(mesh)[6] if sym_cpx else None
    n_b = int(w.shape[0])
    itemsize = int(jnp.dtype(w.dtype).itemsize)
    _eff_room = _resolve_rep_eigh_room(getattr(eigh_plan, "budget_bytes", None), use_live_room=True)
    _use_chol_ortho = _should_use_rsvd_face_chol_ortho(mesh, n_b, ell_i, itemsize, _eff_room)
    _chol_ortho = _rsvd_face_chol_ortho(mesh, n_i, ell_i) if _use_chol_ortho else None
    chol_active = _chol_ortho is not None

    use_warm = (
        v_init is not None
        and v_init.ndim == 3
        and int(v_init.shape[0]) == n_b
        and int(v_init.shape[1]) == n_i
        and 0 < int(v_init.shape[2]) <= ell_i
    )
    ell_prev = int(v_init.shape[2]) if use_warm else 0
    # Only halve initial power depth when >= 75% of the subspace is already warm;
    # on 4x adaptive ladder jumps (e.g. 512 -> 2048), brand-new Gaussian columns need
    # full power depth to certify on Round 0 without forcing extra dilation eigh rounds.
    short_warm = use_warm and (ell_prev >= int(0.75 * ell_i))

    def _make_initial_seed():
        if use_warm:
            if ell_prev == ell_i:
                return v_init, False
            return _rsvd_face_warm_seed(mesh, n_i, ell_prev, ell_i)(v_init), True
        return probe(w), True

    def _ortho_eigh_dist(y):
        cur = y
        for _ in range(2):
            g = gram_fn(cur)
            lam, u_face = eigh_plan.batched(g)
            nxt = ortho_apply_fn(cur, lam, u_face)
            del g, lam, u_face
            safe_delete_owned(cur, y, w, v_init)
            cur = nxt
        return cur

    def _step_ortho(mat):
        nonlocal chol_active
        if chol_active:
            q_out, ok_k = _chol_ortho(mat)
            if bool(jax.device_get(ok_k)):
                return q_out
            safe_delete_owned(q_out, mat, w, v_init)
            chol_active = False
        return _ortho_eigh_dist(mat)

    def _finish_extract(v_cur, y_ext, q_u):
        r_face = mm_ct_fn(q_u, y_ext)
        safe_delete_owned(y_ext, w, v_init)
        dil_face = build_dil_fn(r_face)
        safe_delete_owned(r_face, w, v_init)
        w_d, evec_d_face = eigh_plan.batched(dil_face)
        safe_delete_owned(dil_face, w, v_init)
        s, wh_u, v_right, ok, worst_ratio, rho = finish_dil_fn(
            w, q_u, v_cur, w_d, evec_d_face
        )
        safe_delete_owned(q_u, w, v_init)
        safe_delete_owned(v_cur, w, v_init)
        del w_d, evec_d_face
        return wh_u, s, v_right, ok, worst_ratio, rho

    def _power_and_extract(seed, seed_owned: bool, n_steps: int):
        v = _step_ortho(seed)
        if seed_owned:
            safe_delete_owned(seed, v, w, v_init)
        if sym_cpx:
            if n_steps > 0:
                y0 = mm_fn(w, v)
                safe_delete_owned(v, w, v_init)
                q = _step_ortho(y0)
                safe_delete_owned(y0, q, w, v_init)
                for _ in range(2 * n_steps - 1):
                    yk = mm_conj_b_fn(w, q)
                    safe_delete_owned(q, w, v_init)
                    q = _step_ortho(yk)
                    safe_delete_owned(yk, q, w, v_init)
                v = conj_face_fn(q)
                safe_delete_owned(q, v, w, v_init)
        else:
            for _ in range(n_steps):
                y1 = mm_fn(w, v)
                safe_delete_owned(v, w, v_init)
                u = _step_ortho(y1)
                safe_delete_owned(y1, u, w, v_init)
                y2 = mm_ct_fn(w, u)
                safe_delete_owned(u, w, v_init)
                v = _step_ortho(y2)
                safe_delete_owned(y2, v, w, v_init)
        y_ext = mm_fn(w, v)
        q_u = _step_ortho(y_ext)
        return _finish_extract(v, y_ext, q_u)

    has_round = rounds is not None and 0 <= int(row) < len(rounds)
    known = int(rounds[int(row)]) if has_round else 0
    full_init = max(0, int(n_power) - 1) + known * _RSVD_EXTRA_CHUNK      # a round's three and the check's own
    if short_warm:
        n_init_steps = min(full_init, max(3, (full_init + 1) // 2))
    else:
        n_init_steps = full_init
    n_extra_steps = max(0, _RSVD_EXTRA_CHUNK - 1)

    init_seed, init_owned = _make_initial_seed()
    wh_q, s, vr, ok, ratio, rho = _power_and_extract(init_seed, init_owned, n_init_steps)
    base_max_extra = _rsvd_max_extra(n_i, ell_i)
    max_extra = base_max_extra + (1 if short_warm else 0)
    for rnd in range(max_extra):
        eff_rnd = max(0, rnd - 1) if short_warm else rnd
        if not bool(jax.device_get(need_more_fn(ok, ratio, rho, np.int32(eff_rnd)))):
            break
        safe_delete_owned(vr, wh_q, w, v_init)
        wh_prev = wh_q
        wh_q, s, vr, ok, ratio, rho = _power_and_extract(wh_prev, False, n_extra_steps)
        safe_delete_owned(wh_prev, wh_q, w, v_init)
        known += 1
    if has_round:
        rounds[int(row)] = known
    safe_delete_owned(wh_q, w, v_init)
    if sym_ok_fn is not None:
        ok = bool_and_fn(ok, sym_ok_fn(w))
    return finalize_fn(s, vr, ok)


def _slice_and_pad_face_real(W, n_real, fn, *, mesh=None):
    """Slice a 3D or 4D face stack to ``[:n_real]``, run ``fn``, then zero-pad back."""
    n_batch = int(W.shape[0])
    if n_real is None or int(n_real) >= n_batch or int(n_real) <= 0 or W.ndim not in (3, 4):
        return fn(W)
    keep = int(n_real)
    pad_rows = n_batch - keep
    if mesh is None:
        mesh = W.sharding.mesh
    w_sub = slice_q_span(W, 0, keep, mesh_xy=mesh)
    q_sub = None
    try:
        q_sub, s_sub = fn(w_sub)
    finally:
        safe_delete_owned(w_sub, W, q_sub)
    q_pad = pad_q_array(q_sub, n_batch, mesh_xy=mesh, mode="zero")
    safe_delete_owned(q_sub, q_pad)
    if W.ndim == 3:
        s_pad = tuple(s_sub) + tuple(np.empty(0, dtype=np.float64) for _ in range(pad_rows))
    else:
        n_sub = int(W.shape[1])
        s_pad = tuple(s_sub) + tuple(
            tuple(np.empty(0, dtype=np.float64) for _ in range(n_sub))
            for _ in range(pad_rows)
        )
    return q_pad, s_pad


def _accept_rsvd_rung(
    row: np.ndarray, *, tau: float, cap: int, ell: int, k_cert: int,
    multiplet_tol: float, is_final: bool,
) -> tuple[str, int]:
    """Classify one singular-value row on an adaptive rSVD rung: ``('accept'|'grow'|'fallback', count)``."""
    if row[0] <= 0.0:
        return "fallback", 0
    above = int(np.count_nonzero(row > tau * row[0]))
    c = _close_rsvd_cut(row, min(above, cap), multiplet_tol)
    ref_s = row[k_cert - 1]
    near = np.nonzero(
        (np.arange(ell) >= k_cert - 1)
        & (np.abs(row - ref_s) <= 1e-3 * np.maximum(ref_s, row))
    )[0]
    cert_end = int(near[-1]) + 1 if near.size else k_cert
    if is_final:
        ok = not (c > cert_end or c >= ell or (c < cap and above >= ell))
    else:
        # Intermediate rung requires >= 32 guard columns strictly <= tau * row[0]
        # (or hitting the exact cap inside the certified interior).
        ok = not (c > cert_end or c >= ell - 16 or (c < cap and above > ell - 32))
    if ok:
        return "accept", int(c)
    return ("fallback" if is_final else "grow"), int(c)


def _rung_cert_width(ell: int) -> int:
    """Directions an intermediate rung of ``ell`` columns certifies: all but a quarter of them, 32 at least."""
    return ell - max(32, ell // 4)


def _first_rung(ladder, rank: int) -> int:
    """The first rung that certifies ``rank`` directions, else the last: those before it cannot be accepted."""
    return next((k for k, ell in enumerate(ladder[:-1]) if _rung_cert_width(ell) >= rank), len(ladder) - 1)


def _rsvd_adaptive_ladder(
    n: int, cap: int, ell_full: int, *, mesh=None, face_mode: bool = False,
) -> tuple[int, ...]:
    """Build a mesh-divisible 4x probe ladder ending at ``ell_full``.

    Low-rank line matrices (e.g. rank 35-40 under cap 705 -> ell_full 1412, or
    rank ~300 under cap 3750 -> ell_full 7504) certify on the first small rung
    with 10-30x fewer GEMM FLOPs and zero rank-deficient fallback overhead,
    while high-rank spectra step 4x cleanly (``128 -> 512 -> 2048 -> ell_full``)
    with <= 0.35x worst-case ladder overhead and at most 2-3 compiled rungs.
    """
    ell_full = int(ell_full)
    if ell_full <= 160:
        return (ell_full,)
    step = math.lcm(int(mesh.shape["x"]), int(mesh.shape["y"])) if (face_mode and mesh is not None) else 1
    ell_0 = -(-128 // step) * step
    if ell_0 >= int(0.75 * ell_full):
        return (ell_full,)
    rungs: list[int] = []
    cur = ell_0
    while cur < int(0.75 * ell_full):
        rungs.append(int(cur))
        cur *= 4
    rungs.append(ell_full)
    return tuple(rungs)


def _randomized_right_singular_vectors(
    W, tau, *, eigh_plan, column_extent, multiplet_tol=1e-6, real_rows=None, max_rank=None,
    symmetric_complex=False, rank_hint=None, rounds=None,
):
    """Fast deterministic block subspace iteration for top-``r`` right singular vectors.

    Matches :func:`distrib_la.right_singular_vectors`'s exact contract (cutoff,
    ``max_rank`` cap, multiplet closure, synthetic-row zeroing, caller column
    padding, 3D and 4D leading-axis preservation) at ``O(N_mu^2 r)`` instead of
    ``O(N_mu^3)`` dense ``eigh(W^H W)``.  Uses adaptive 4x probe stepping
    (``128 -> 512 -> ... -> ell_full``) with warm-start extension across rungs,
    accepting an intermediate rung ONLY when all live rows self-certify their
    active singular modes + boundary multiplets strictly inside the certified
    interior with >= 32 guard columns below ``tau * s_max``. Falls back
    transparently to exact ``distrib_la.right_singular_vectors`` whenever
    ``max_rank`` is absent, ``n`` is small, or the final rung does not certify.
    When ``symmetric_complex`` is True (or a per-parent boolean mask), strictly
    verified complex-symmetric ``W^T = W`` slabs use one-sided Takagi stepping
    with zero ``W^H`` ``ppermute`` transposes.
    ``rank_hint``: per row the directions a similar matrix had (:class:`LineSelection`: the same
    parent one frequency before); the rungs that cannot hold them are not tried. ``rounds``: per row
    the further rounds it needed, updated here (:func:`_rsvd_face_distributed`).
    """
    mesh = eigh_plan.mesh
    face_mode = is_face_stack(W)
    n_batch = int(W.shape[0]) if W.ndim >= 1 else 0
    n_real = n_batch if real_rows is None else min(n_batch, int(real_rows))
    hint_seq = None if rank_hint is None else tuple(int(r) for r in rank_hint)

    if face_mode and W.ndim in (3, 4) and 0 < n_real < n_batch:
        sub_mask = _normalize_symmetric_complex_mask(
            symmetric_complex, n_batch, ordered=False, real=n_real,
        )[:n_real]
        sub_sym = (
            False
            if not bool(sub_mask.any())
            else (True if bool(sub_mask.all()) else tuple(bool(v) for v in sub_mask))
        )
        return _slice_and_pad_face_real(
            W, n_real,
            lambda w_sub: _randomized_right_singular_vectors(
                w_sub, tau, eigh_plan=eigh_plan, column_extent=column_extent,
                multiplet_tol=multiplet_tol, real_rows=None, max_rank=max_rank,
                symmetric_complex=sub_sym, rank_hint=hint_seq, rounds=rounds),
            mesh=mesh,
        )

    def fallback():
        return distrib_la.right_singular_vectors(
            W, tau, eigh_plan=eigh_plan, column_extent=column_extent,
            multiplet_tol=multiplet_tol,
            real_rows=None if face_mode else real_rows,
            max_rank=max_rank)

    if max_rank is None or W.ndim not in (3, 4) or W.shape[-2] != W.shape[-1] or W.dtype != jnp.complex128:
        return fallback()
    n = int(W.shape[-1])
    cap = int(max_rank)
    ell_full = _rsvd_oversampled_rank(n, cap, mesh=mesh, face_mode=face_mode)
    if ell_full is None:
        return fallback()
    if face_mode:
        face_spec = P(*((None,) * (W.ndim - 2)), "x", "y")
        sh_w = getattr(W, "sharding", None)
        if not (isinstance(sh_w, NamedSharding) and sh_w.is_equivalent_to(NamedSharding(mesh, face_spec), W.ndim)):
            return fallback()
        leading = tuple(int(d) for d in W.shape[:-2])
        n_flat = int(math.prod(leading))
        if n_flat < 1:
            return fallback()
        tau = float(tau)
        multiplet_tol = float(multiplet_tol)
        cert_floor = _rsvd_cert_floor_for_tau(tau)
        ladder = _rsvd_adaptive_ladder(n, cap, ell_full, mesh=mesh, face_mode=True)
        plan_budget = getattr(eigh_plan, "budget_bytes", None)
        slicer = None if (W.ndim == 3 and n_flat == 1) else _take_face_slab(mesh, W.ndim)
        rung_kernels: dict[tuple[int, bool], object] = {}
        v_rows: list = []
        spec_rows: list[np.ndarray] = []
        counts_f: list[int] = []
        row_is_fb: list[bool] = []
        sel_rows: list = []
        sym_mask_f = _normalize_symmetric_complex_mask(
            symmetric_complex, int(leading[0]), ordered=False, real=n_real,
        )
        sym_per_parent = tuple(bool(v) for v in sym_mask_f)
        sym_scalar = False
        s4_stride = int(leading[1]) if W.ndim == 4 else 1

        def _cleanup_face():
            safe_delete(*v_rows, *sel_rows)
            v_rows.clear()
            sel_rows.clear()

        try:
            # Walk one (1, n, n) slab at a time (honoring chunk=1 law and LineSelection.eigh_bytes depth=1):
            # 1x HBM, independent adaptive rung stopping with warm-start extension, per-row fallback.
            for i in range(n_flat):
                slab_i = W if slicer is None else slicer(W, device_index(mesh, i))
                parent_idx = i // s4_stride
                sym_i = (
                    sym_per_parent[parent_idx]
                    if (sym_per_parent is not None and parent_idx < len(sym_per_parent))
                    else sym_scalar
                )
                need_row_fb = False
                v_i = None
                v_prev = None
                row_spec = None
                c_i = 0
                try:
                    first = (
                        0 if hint_seq is None
                        else _first_rung(ladder, hint_seq[parent_idx] if parent_idx < len(hint_seq) else 0)
                    )
                    for rung_idx, ell in enumerate(ladder[first:], first):
                        is_final = rung_idx == len(ladder) - 1
                        k_cert = (
                            max(1, min(cap, ell - 1))
                            if is_final
                            else max(1, min(cap, _rung_cert_width(ell)))
                        )
                        if _should_use_distributed_rsvd_dilation(1, ell, room_bytes=plan_budget):
                            s_dev, v_dev = _rsvd_face_distributed(
                                slab_i, mesh, n, ell, eigh_plan=eigh_plan,
                                k_cert=k_cert, cert_floor=cert_floor,
                                symmetric_complex=sym_i, v_init=v_prev, rounds=rounds, row=parent_idx,
                            )
                        else:
                            k_key = (rung_idx, sym_i)
                            kern = rung_kernels.get(k_key)
                            if kern is None:
                                kern_kw = {"k_cert": k_cert, "cert_floor": cert_floor}
                                if sym_i:
                                    kern_kw["symmetric_complex"] = True
                                kern = _rsvd_face_kernel(mesh, n, ell, **kern_kw)
                                rung_kernels[k_key] = kern
                            if (
                                v_prev is not None
                                and int(v_prev.shape[-1]) < int(ell)
                                and hasattr(kern, "call_warm")
                            ):
                                seed_w = _rsvd_face_warm_seed(
                                    mesh, n, int(v_prev.shape[-1]), int(ell),
                                )(v_prev)
                                safe_delete(v_prev)
                                v_prev = None
                                try:
                                    s_dev, v_dev = kern.call_warm(slab_i, seed_w)
                                finally:
                                    safe_delete(seed_w)
                            else:
                                s_dev, v_dev = kern(slab_i)
                        safe_delete_owned(v_prev, v_dev)
                        v_prev = None
                        s_host_1 = np.asarray(jax.device_get(s_dev), dtype=np.float64)
                        safe_delete(s_dev)
                        if not np.all(np.isfinite(s_host_1)):
                            if is_final:
                                safe_delete(v_dev)
                                need_row_fb = True
                                break
                            # Preserve finite subspace from rung ell_0 to warm-start rung ell_1 > ell_0.
                            v_prev = v_dev
                            continue
                        status, c = _accept_rsvd_rung(
                            s_host_1[0], tau=tau, cap=cap, ell=ell, k_cert=k_cert,
                            multiplet_tol=multiplet_tol, is_final=is_final,
                        )
                        if status == "accept":
                            v_i, row_spec, c_i = v_dev, s_host_1[0], c
                            break
                        if status == "fallback":
                            safe_delete(v_dev)
                            need_row_fb = True
                            break
                        # Keep converged rung ell_0 subspace to warm-start rung ell_1 > ell_0.
                        v_prev = v_dev
                    if (need_row_fb or v_i is None or row_spec is None) and sym_i:
                        # Before jumping to O(N^3) full eigh(W^H W), retry the final rung
                        # with exact two-sided rSVD (symmetric_complex=False): handles any
                        # LU-perturbed or non-symmetric matrix in O(N^2 ell) instead of O(N^3).
                        safe_delete_owned(v_prev, v_i)
                        v_prev = None
                        v_i = None
                        row_spec = None
                        ell_f = ladder[-1]
                        k_cert_f = max(1, min(cap, ell_f - 1))
                        if _should_use_distributed_rsvd_dilation(1, ell_f, room_bytes=plan_budget):
                            s_dev, v_dev = _rsvd_face_distributed(
                                slab_i, mesh, n, ell_f, eigh_plan=eigh_plan,
                                k_cert=k_cert_f, cert_floor=cert_floor,
                                symmetric_complex=False, v_init=None,
                            )
                        else:
                            k_key_fb = (len(ladder) - 1, False)
                            kern_fb = rung_kernels.get(k_key_fb)
                            if kern_fb is None:
                                kern_fb = _rsvd_face_kernel(
                                    mesh, n, ell_f, k_cert=k_cert_f, cert_floor=cert_floor,
                                )
                                rung_kernels[k_key_fb] = kern_fb
                            s_dev, v_dev = kern_fb(slab_i)
                        s_host_fb = np.asarray(jax.device_get(s_dev), dtype=np.float64)
                        safe_delete(s_dev)
                        if np.all(np.isfinite(s_host_fb)):
                            status_fb, c_fb = _accept_rsvd_rung(
                                s_host_fb[0], tau=tau, cap=cap, ell=ell_f, k_cert=k_cert_f,
                                multiplet_tol=multiplet_tol, is_final=True,
                            )
                            if status_fb == "accept":
                                v_i, row_spec, c_i = v_dev, s_host_fb[0], c_fb
                                need_row_fb = False
                            else:
                                safe_delete(v_dev)
                        else:
                            safe_delete(v_dev)
                    if need_row_fb or v_i is None or row_spec is None:
                        safe_delete_owned(v_prev, v_i)
                        v_prev = None
                        if n_flat == 1:
                            _cleanup_face()
                            return fallback()
                        q_fb, s_fb = distrib_la.right_singular_vectors(
                            slab_i, tau, eigh_plan=eigh_plan, column_extent=column_extent,
                            multiplet_tol=multiplet_tol, real_rows=None, max_rank=max_rank,
                        )
                        row_fb = np.asarray(s_fb[0], dtype=np.float64)
                        v_rows.append(q_fb)
                        spec_rows.append(row_fb)
                        counts_f.append(int(row_fb.size))
                        row_is_fb.append(True)
                    else:
                        v_rows.append(v_i)
                        spec_rows.append(row_spec)
                        counts_f.append(c_i)
                        row_is_fb.append(False)
                finally:
                    safe_delete_owned(v_prev, v_i)
                    safe_delete_owned(slab_i, W)

            largest = max(counts_f) if counts_f else 0
            extent = int(column_extent(largest))
            if extent < largest or extent < 1 or extent % int(mesh.shape["y"]):
                _cleanup_face()
                return fallback()
            from common.collectives import device_put_process_local
            rep_sh = NamedSharding(mesh, P())
            selector = _rsvd_select_face_columns(mesh, extent)
            for i in range(n_flat):
                v_cur = v_rows[i]
                v_rows[i] = None
                if row_is_fb[i] and int(v_cur.shape[-1]) == extent:
                    sel_rows.append(v_cur)
                else:
                    c_dev = device_put_process_local(np.asarray([counts_f[i]], dtype=np.int64), rep_sh)
                    sel_rows.append(selector(v_cur, c_dev))
                    safe_delete(v_cur)
            if W.ndim == 3 and n_flat == 1:
                q_out = sel_rows.pop()
            else:
                q_out = _stack_face_slabs(mesh, leading)(*sel_rows)
                _cleanup_face()
        except BaseException:
            _cleanup_face()
            raise
        if W.ndim == 4:
            b4, s4 = leading
            spectra = tuple(
                tuple(
                    np.array(spec_rows[bi * s4 + si][:counts_f[bi * s4 + si]], dtype=np.float64, copy=True)
                    for si in range(s4)
                )
                for bi in range(b4)
            )
        else:
            spectra = tuple(
                np.array(spec_rows[i][:counts_f[i]], dtype=np.float64, copy=True)
                for i in range(n_flat)
            )
        return q_out, spectra

    if W.ndim == 4:
        b4, s4 = int(W.shape[0]), int(W.shape[1])
        if b4 < 1 or s4 < 1:
            return fallback()
        sh4 = getattr(W, "sharding", None)
        ndev = int(mesh.size)
        exp_sh4 = NamedSharding(mesh, P(("x", "y"), None, None, None))
        if (b4 % ndev != 0
                or not (isinstance(sh4, NamedSharding) and sh4.is_equivalent_to(exp_sh4, 4))):
            return fallback()
        w_flat = _flatten_batch_leading(mesh)(W)
        real_rows_flat = None if real_rows is None else int(real_rows) * s4
        q_flat = None
        try:
            q_flat, spectra_flat = _randomized_right_singular_vectors(
                w_flat, tau, eigh_plan=eigh_plan, column_extent=column_extent,
                multiplet_tol=multiplet_tol, real_rows=real_rows_flat, max_rank=max_rank,
                rank_hint=hint_seq,
            )
        finally:
            safe_delete_owned(w_flat, W, q_flat)
        q_4d = _unflatten_batch_leading(mesh, (b4 // int(mesh.size), s4))(q_flat)
        safe_delete_owned(q_flat, q_4d)
        spectra_4d = tuple(
            tuple(spectra_flat[i * s4 + j] for j in range(s4))
            for i in range(b4)
        )
        return q_4d, spectra_4d
    tau = float(tau)
    multiplet_tol = float(multiplet_tol)
    cert_floor = _rsvd_cert_floor_for_tau(tau)
    ladder = _rsvd_adaptive_ladder(n, cap, ell_full, mesh=mesh, face_mode=False)

    s_host = None
    v_dev = None
    counts = None
    # One rung serves every row, so it has to hold the largest.
    first = 0 if hint_seq is None else _first_rung(ladder, max(hint_seq, default=0))
    for rung_idx, ell in enumerate(ladder[first:], first):
        is_final = rung_idx == len(ladder) - 1
        k_cert = (
            max(1, min(cap, ell - 1))
            if is_final
            else max(1, min(cap, _rung_cert_width(ell)))
        )
        batch_fn = _rsvd_batch_kernel(
            mesh, n, ell, cap=k_cert, tau=tau, multiplet_tol=multiplet_tol
        )
        s_dev, v_dev = batch_fn(W, device_index(mesh, n_real))
        s_host = np.asarray(jax.device_get(s_dev), dtype=np.float64)
        if not np.all(np.isfinite(s_host)):
            if is_final and batch_fn is not None and n_real > 1:
                row_ok = np.all(np.isfinite(s_host), axis=-1)
                n_bad_live = int(np.count_nonzero(~row_ok[:n_real]))
                if 0 < n_bad_live < n_real and hasattr(batch_fn, "_get_fallback_kernel"):
                    from common.collectives import device_put_process_local
                    skip_all = np.ones((n_batch,), dtype=bool)
                    skip_all[:n_real] = row_ok[:n_real]
                    skip_dev = device_put_process_local(skip_all, NamedSharding(mesh, P()))
                    s_dev, v_dev = batch_fn._get_fallback_kernel()(W, s_dev, v_dev, skip_dev)
                    s_host = np.asarray(jax.device_get(s_dev), dtype=np.float64)
            if not np.all(np.isfinite(s_host)):
                safe_delete(s_dev, v_dev)
                if is_final:
                    return fallback()
                continue
        rung_counts: list[int] = []
        rung_status = "accept"
        for i in range(n_batch):
            if i >= n_real:
                rung_counts.append(0)
                continue
            status, c = _accept_rsvd_rung(
                s_host[i], tau=tau, cap=cap, ell=ell, k_cert=k_cert,
                multiplet_tol=multiplet_tol, is_final=is_final,
            )
            if status != "accept":
                rung_status = status
                break
            rung_counts.append(c)
        if rung_status == "accept":
            safe_delete(s_dev)
            counts = rung_counts
            break
        safe_delete(s_dev, v_dev)
        if rung_status == "fallback":
            return fallback()

    if counts is None or v_dev is None or s_host is None:
        return fallback()
    largest = max(counts) if counts else 0
    extent = int(column_extent(largest))
    from common.collectives import device_put_process_local
    counts_dev = device_put_process_local(
        np.asarray(counts, dtype=np.int64), NamedSharding(mesh, P()))
    q_out = _rsvd_select_batch_columns(mesh, extent)(v_dev, counts_dev)
    safe_delete_owned(v_dev, q_out)
    spectra = tuple(
        np.array(s_host[i, :c], dtype=np.float64, copy=True)
        for i, c in enumerate(counts))
    return q_out, spectra


def _select(k, W, entries, kind, index, recipe, *, real, eigh_plan, column_extent, logical_n,
            symmetric_complex=False, rank_hint=None, rounds=None):
    """Directions of every ``kind`` entry, one batched service call over [parent x sample].

    Line supports take the right singular vectors of W above the relative cutoff,
    at most the line cap, closed over the boundary multiplet (computed via
    deterministic block subspace iteration at ``O(N_mu^2 r)`` with automatic
    exact fallback); imaginary supports take the leading eigenvectors of -Herm W.
    Each row's count and multiplet closure read that row's own spectrum only.
    Returns ``(Q [.., e, n, r], spectra)``.
    """
    spectral_rows = (
        real if (not is_face_stack(W) or (real is not None and int(real) < int(W.shape[0])))
        else None
    )
    tol = recipe["multiplet_relative_tolerance"]
    rows = tuple(index[sid] for sid, _ in entries)
    # A one-sample stack or identity sample order needs no take copy/compile.
    stack = (W if (W.ndim == 3 and len(entries) == 1)
             or (W.ndim == 4 and rows == tuple(range(W.shape[1])))
             else k.take(rows)(W))
    if kind == "line":
        return _randomized_right_singular_vectors(
            stack, recipe["direction_cutoff"], eigh_plan=eigh_plan, column_extent=column_extent,
            multiplet_tol=tol, real_rows=spectral_rows, max_rank=recipe.get("line_direction_cap"),
            symmetric_complex=symmetric_complex, rank_hint=rank_hint, rounds=rounds)
    width = min(logical_n, max(1, int(recipe["imaginary_width"])))
    return leading_response_directions(
        stack, width, eigh_plan=eigh_plan, column_extent=column_extent,
        multiplet_tol=tol, real_rows=spectral_rows,
        herm_sign=-1.0, _herm_fallback=k.negative_hermitian,
        min_extent=int(column_extent(width)), floor=recipe.get("imaginary_direction_floor"))


def is_face_stack(array):
    from gw.tangential_execution import is_face
    return is_face(array)


def _needs_partner(z, kind, *, ordered):
    """Whether a fitted role's conjugate state takes partner directions (W 29)."""
    s = z if ordered else z ** 2
    return bool(ordered and s.imag != 0 and (kind == "imaginary" or s.real == 0))


def _sample_states(k, W, dW, j, z, kind, direction, widths, recipe, *, ordered, real, eigh_plan,
                   column_extent, prepared=None, points=None, jz=None, symmetric_complex=False,
                   return_conj_q_mask: bool = False):
    """The states one fitted role of one sample contributes, before its mirrors.

    ``direction`` [.., n, r] is the role's selection. The state at the node
    acts with W and dW there; a line support off the real s axis (and every
    ordered support) adds the conjugate state: on O = W Q for Re z != 0 (or
    ``conj(Q)`` with ``O(s*) = conj(O(s))``, ``D(s*) = conj(D(s))`` when
    ``symmetric_complex`` requests it for a parent, ``not ordered``, AND
    ``(W, dW)`` explicitly certify transpose symmetry ``W^T == W, dW^T == dW``),
    else (ordered, Re z = 0) on the part of O outside span(Q) (W 29), per-slot
    widths, 0 allowed. Returns ``(states, flags, counts)`` (plus the certified
    per-parent ``conj_q_mask`` when ``return_conj_q_mask=True``): states
    ``(node, direction, output, action)`` with the action dW/dz (ordered) or
    dW/ds (TRS).

    ``prepared`` ``(state, (directions, widths))``: the role's original state and
    its partner directions, already formed for the whole round
    (:func:`_prepare_partners`); the same arrays this function would form.
    """
    states, flags, counts = [], [], []
    s = z if ordered else z ** 2
    n_batch = int(W.shape[0])
    n_real = n_batch if real is None else min(n_batch, int(real))
    if (prepared is None and (ordered or kind == "line") and s.imag != 0
            and not (ordered and (kind == "imaginary" or s.real == 0))):
        req_mask = _normalize_symmetric_complex_mask(
            symmetric_complex, n_batch, ordered=ordered, real=n_real,
        )
        if n_real > 0 and bool(req_mask[:n_real].any()):
            sym_ok_fn = getattr(k, "pair_sym_ok", None)
            if sym_ok_fn is not None:
                cert_mask = np.asarray(jax.device_get(sym_ok_fn(W, dW, j)), dtype=bool).reshape(-1)
                eff_mask = req_mask & cert_mask[:n_batch]
            else:
                eff_mask = np.zeros((n_batch,), dtype=bool)
            if n_real < n_batch:
                eff_mask[n_real:] = False
        else:
            eff_mask = np.zeros((n_batch,), dtype=bool)

        if n_real > 0 and bool(eff_mask[:n_real].all()):
            o0, a0, q1, o1, a1 = k.act_pair_sym()(W, dW, j, direction)
            res = ([(s, direction, o0, a0), (s.conjugate(), q1, o1, a1)],
                   [False, True], [widths, widths])
        elif n_real > 0 and bool(eff_mask[:n_real].any()):
            mesh_k = getattr(k, "mesh", None)
            if mesh_k is None and eigh_plan is not None:
                mesh_k = eigh_plan.mesh
            layout_k = getattr(k, "layout", "face" if is_face_stack(W) else "batch")
            mask_spec = P() if layout_k == "face" else P(("x", "y"), None, None)
            mask_dev = device_put_process_local_cached(
                np.ascontiguousarray(eff_mask.reshape(n_batch, 1, 1)),
                NamedSharding(mesh_k, mask_spec),
            )
            o0, a0, q1, o1, a1 = k.act_pair_masked()(W, dW, j, direction, mask_dev)
            res = ([(s, direction, o0, a0), (s.conjugate(), q1, o1, a1)],
                   [False, True], [widths, widths])
        else:
            o0, a0, o1, a1 = k.act_pair(bool(ordered))(W, dW, j, direction, points, jz)
            res = ([(s, direction, o0, a0), (s.conjugate(), o0, o1, a1)],
                   [False, True], [widths, widths])
        return (*res, eff_mask) if return_conj_q_mask else res
    for conjugate in ((False, True) if (ordered or kind == "line") and s.imag != 0 else (False,)):
        state_widths = widths
        if prepared is not None and not conjugate:
            states.append(prepared[0])
            flags.append(False)
            counts.append(state_widths)
            continue
        if conjugate and ordered and (kind == "imaginary" or s.real == 0):
            direction, state_widths = (prepared[1] if prepared is not None else _round_partner_directions(
                states[-1][1], states[-1][2], recipe["direction_cutoff"], real=real,
                kernels=k, eigh_plan=eigh_plan, column_extent=column_extent,
                tol=recipe["multiplet_relative_tolerance"]))
        elif conjugate:
            direction = states[-1][2]
        output, action = k.act(bool(conjugate), (2, bool(conjugate)) if ordered else None)(
            W, dW, j, direction, points, jz)
        states.append((s.conjugate() if conjugate else s, direction, output, action))
        flags.append(conjugate)
        counts.append(state_widths)
    if return_conj_q_mask:
        return states, flags, counts, np.zeros((n_batch,), dtype=bool)
    return states, flags, counts


def _mirror_states(k, states, flags, z, *, W=None, dW=None, j=None, partner=None, mesh_xy, points, jz):
    """Ordered states X(-node) on each state's directions (W 25).

    They act with W_q(-conj z) = conj(W_{-q}(z)): the original state at z needs
    its adjoint to reach -z, the conjugate state at conj z needs it directly.
    At Re z = 0, -conj z = z and the sample is its own partner; otherwise
    ``partner`` is the (value, derivative) pair of the minus-q partner W_q(-conj z)
    in the stack layout of W. dW/dz at the mirror node is -2 node dW/ds(-conj z).
    """
    if z.real != 0:
        if partner is None:
            raise ValueError("GATE tangential_minus_q_partner: a line support off the imaginary axis "
                             "needs W_q(-conj z) on the ordered route")
        xs = k.stack(*[st[1] for st in states])
        flat = k.minus_q_partner(tuple(flags))(
            partner[0], partner[1], xs, device_index(mesh_xy, 0), points, jz)
        results = [(flat[2 * i], flat[2 * i + 1]) for i in range(len(states))]
        del xs
    else:
        # An imaginary support's states act one at a time, each on its own panel.
        results = [k.act(not flag, (-2, bool(flag)))(W, dW, j, st[1], points, jz)
                   for st, flag in zip(states, flags)]
    return [(-st[0], st[1], output, action) for st, (output, action) in zip(states, results)]


def _roles(entries, counts, ranks, column_extent, **extra):
    """Per-slot role records of consecutive states (width and carrier per slot)."""
    rows = [[] for _ in range(ranks)]
    for (sid, label, conjugate), widths in zip(entries, counts):
        for r, width in enumerate(widths):
            rows[r].append({"sample_id": sid, "role": label, "conjugate": conjugate,
                            "width": int(width), "carrier_width": column_extent(int(width)), **extra})
    return rows


def line_sample_states(W, dW, recipe, *, sid, ordered, real, mesh_xy, eigh_plan,
                       column_extent, logical_n, symmetric_complex=False, rank_hint=None, rounds=None):
    """Directions and the states at z (and conj z) of one fitted line sample, Re z != 0.

    The producer's half of the constructor's selection (``select_round_states``):
    ``W``/``dW`` hold this one sample's value and s-derivative for a stack of
    parents, ``[B,1,n,n]`` in batch layout (rows ``>= real`` synthetic) or
    ``[B,1,n_X,n_Y]`` on the face. The directions are the right singular vectors
    of W above the cutoff, at most the line cap, whole multiplets, each parent's
    count read from its own spectrum; the states and actions follow
    ``_sample_states``. Returns ``dict(states, flags, counts)`` with counts
    int [B]; ordered mirrors follow from ``line_sample_mirrors`` once the minus-q
    partner exists.
    """
    k = _round_kernels(eigh_plan.mesh, "face" if is_face_stack(W) else "batch")
    entries = [(s, label) for s, label in _role_entries(recipe) if s == sid]
    if not entries or any(not label.startswith("line:") for _, label in entries):
        raise ValueError(f"GATE tangential_line_panel: sample {sid} is not a fitted line support")
    z = _sample_point(recipe, sid)
    if z.real == 0:
        raise ValueError(f"GATE tangential_line_panel: sample {sid} lies on the imaginary axis; it stays dense")
    # Never permit complex-symmetric shortcut on ordered (broken-TRS / vertex) routes.
    n_batch = int(W.shape[0])
    n_real = n_batch if real is None else min(n_batch, int(real))
    sym_mask = _normalize_symmetric_complex_mask(
        symmetric_complex, n_batch, ordered=ordered, real=n_real,
    )
    sym_for_select = (
        False
        if not bool(sym_mask[:n_real].any())
        else (True if bool(sym_mask[:n_real].all()) else sym_mask)
    )
    q_all, values = _select(k, W, entries[:1], "line", {sid: 0}, recipe, real=real, eigh_plan=eigh_plan,
                            column_extent=column_extent, logical_n=logical_n,
                            symmetric_complex=sym_for_select, rank_hint=rank_hint, rounds=rounds)
    if W.ndim == 3:
        direction, widths = q_all, tuple(int(row.size) for row in values)
    else:
        direction = k.column(q_all, device_index(mesh_xy, 0))
        widths = tuple(int(row[0].size) for row in values)
    del q_all
    if any(w < 1 or w > logical_n for w in widths[:real]):
        raise ValueError(f"GATE tangential_directions: got: ranks {widths[:real]}; want: 1..{logical_n}; why: empty or padded physical direction set")
    states, flags, counts, conj_q_mask = _sample_states(
        k, W, dW, device_index(mesh_xy, 0), z, "line", direction, widths,
        recipe, ordered=ordered, real=real, eigh_plan=eigh_plan,
        column_extent=column_extent,
        points=sample_points(mesh_xy, recipe), jz=device_index(mesh_xy, sid),
        symmetric_complex=sym_mask, return_conj_q_mask=True,
    )
    conj_dir = "conj_q" if (n_real > 0 and bool(conj_q_mask[:n_real].all())) else "output"
    return dict(
        states=states, flags=flags, counts=np.asarray(widths, np.int64),
        conj_q_mask=conj_q_mask, conjugate_direction=conj_dir,
    )


def line_sample_mirrors(line, partner, recipe, *, sid, mesh_xy):
    """Ordered mirror states of one line sample on its stored directions (``_mirror_states``)."""
    k = _round_kernels(mesh_xy, "face" if is_face_stack(partner[0]) else "batch")
    return _mirror_states(k, line["states"], line["flags"], _sample_point(recipe, sid),
                          partner=partner, mesh_xy=mesh_xy, points=sample_points(mesh_xy, recipe),
                          jz=device_index(mesh_xy, sid))


@lru_cache(maxsize=None)
def selection_layout(mesh, execution, nq):
    """Programs between the producer's face stacks and the selection layout.

    ``move`` takes a face stack [nq, m, n] to the selection layout: whole
    parents per rank in batch layout [B, m, n] (B = nq padded to P, the
    padding rows synthetic; a stack already there stays), or leaves the
    face; ``axis`` adds the one-sample
    axis [B, 1, m, n]. ``to_face`` takes panel fields [B, m, r] back to the
    face and stacks them [nq, F, m_X, r_Y].
    """
    from gw.tangential_local import batch_stack_to_face
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))

    def stack_fields(*fields):
        return jnp.stack(fields, axis=1)[:nq]

    def expand_sample_axis(a):
        return a[:, None]

    stack = jax.jit(stack_fields, out_shardings=face4)
    axis = jax.jit(expand_sample_axis, out_shardings=(
        face4 if execution == "face" else NamedSharding(mesh, P(("x", "y"), None, None, None))))
    if execution == "face":
        return (lambda a: a), axis, stack
    # One exchange for the whole panel set: the fields are stacked in batch
    # layout and moved together, not one batch_to_face per field.
    return ((lambda a: a if distrib_la.is_batch_layout(a, mesh) else distrib_la.batch_layout(a, mesh)),
            axis, batch_stack_to_face(mesh, nq))


class LineSelection:
    """The producer's direction selection at the fitted line samples (Re z != 0).

    A line support's directions and every action the pencil reads from it
    depend on that one sample (``line_sample_states``), so the producer
    selects them while W(z), dW/ds and the minus-q partner are in hand and the
    bank stores only the panels. ``families`` lists each endpoint family as
    ``dict(name, index, recipe, logical_n, rows, cross)``; ``block(value, (f, g))``
    returns the (f, g) endpoint block of a face-tiled operator [nq, d, d] as a
    selection stack [B, 1, n_f, n_g], in the order and with the padding the
    constructor reads it. A family with ``cross`` also stores the actions of
    the rectangles (g, f) and (f, g), g the other family, on its directions.
    ``execution`` is 'local' (whole parents per rank, the q-local kernels) or
    'face'; ``eigh_backend`` is the deck's eigh request for a face plan
    (``LinalgResolution.eigh_backend``), ``room`` a face plan's room per rank
    (``line_selection_room``: what the selection's admission leaves).
    """

    def __init__(self, families, block, *, mesh_xy, ordered, execution, nq, eigh_backend, room=None,
                 symmetric_complex: bool = False):
        from gw.tangential_capacity import constructor_eigenplan
        if execution == "face" and room is None:
            raise ValueError("GATE tangential_line_room: got: a face line selection with no room; "
                             "want: line_selection_room of its admission; why: distrib_la refuses "
                             "every eigh stack in room 0")
        self.room = room
        self.families, self.block, self.mesh = families, block, mesh_xy
        self.ordered, self.execution, self.nq = bool(ordered), execution, int(nq)
        # Complex-symmetric W^T = W holds strictly for TRS-even (not ordered) TRIM charge parents.
        if self.ordered:
            self.symmetric_complex = False
        elif isinstance(symmetric_complex, (tuple, list, np.ndarray)):
            sym_m = _normalize_symmetric_complex_mask(symmetric_complex, self.nq, ordered=False)
            if self.nq > 0 and bool(sym_m.all()):
                self.symmetric_complex = True
            elif not bool(sym_m.any()):
                self.symmetric_complex = False
            else:
                self.symmetric_complex = tuple(bool(v) for v in sym_m)
        else:
            self.symmetric_complex = bool(symmetric_complex)
        self.extent = port_extent(mesh_xy)
        self._ranks: dict[tuple[str, int], int] = {}     # directions of (family, parent) one frequency before
        self._rounds: dict[tuple[str, int], int] = {}    # and the further rounds their selection needed
        self.to_face = selection_layout(mesh_xy, execution, self.nq)[2]
        self.plans = {f["name"]: constructor_eigenplan(mesh_xy, f["rows"], execution, room=room,
                                                       backend=eigh_backend)
                      for f in families}

    def _rectangles(self, value, slope):
        """The off-diagonal endpoint blocks of one operator pair, cut once for every family.

        Family f's cross actions read (g, f) and (f, g) of the value and the
        slope, g the other family, so the two families share these four blocks.
        """
        cut = {e: (self.block(value, e), self.block(slope, e)) for e in ((1, 0), (0, 1))}
        return {(f, g): (cut[(g, f)][0], cut[(f, g)][0], cut[(g, f)][1], cut[(f, g)][1])
                for f, g in ((0, 1), (1, 0))}

    def _cross(self, family, rectangles, states, *, mirror):
        from gw.tangential_sectors import _local_cross_action_program
        from gw.tangential_execution import cross_action_program
        f = family["index"]
        rectangles = rectangles[(f, 1 - f)]
        # A mirror state acts with the minus-q partner's rectangles.
        panels = (None,) * 4 + rectangles if mirror else rectangles
        sample = device_index(self.mesh, 0)
        rep_sh = NamedSharding(self.mesh, P())
        out = []
        for conjugate, state in zip((False, True), states):
            program = (cross_action_program(self.mesh, mirror, False, conjugate) if self.execution == "face"
                       else _local_cross_action_program(self.mesh, mirror, False, conjugate))
            node_dev = device_put_process_local_cached(np.complex128(state[0]), rep_sh)
            out.extend(program(panels, state[1], node_dev, sample))
        return out

    def _cut(self, operands):
        """Every block the selection reads of the pair ``operands`` = [W(z), dW/ds], which it
        empties: the caller's pair is freed once its blocks are cut, before any eigh.
        Returns ``(diagonal blocks by family, rectangles or None)``."""
        value, slope = operands
        operands.clear()
        blocks = {f["name"]: (self.block(value, (f["index"],) * 2), self.block(slope, (f["index"],) * 2))
                  for f in self.families}
        rectangles = (self._rectangles(value, slope)
                      if any(family["cross"] for family in self.families) else None)
        return blocks, rectangles

    def select(self, sid, operands, *, real_rows=None, symmetric_complex=None, first_parent=0):
        """Directions and the states at z and conj z of every family, from ``operands`` =
        [W(z), dW/ds] (emptied, :meth:`_cut`) of the parents from ``first_parent`` on."""
        eff_real = self.nq if real_rows is None else min(self.nq, int(real_rows))
        eff_sym = self.symmetric_complex if symmetric_complex is None else (
            False if self.ordered else symmetric_complex
        )
        blocks, rectangles = self._cut(operands)
        lines = {}
        rounds_map = getattr(self, "_rounds", None)
        for family in self.families:
            W, dW = blocks.pop(family["name"])
            parents = [(family["name"], int(first_parent) + i) for i in range(self.nq)]
            real_parents = parents[:eff_real]
            rounds = [0 if rounds_map is None else rounds_map.get(p, 0) for p in real_parents]
            lines[family["name"]] = line_sample_states(
                W, dW, family["recipe"], sid=sid, ordered=self.ordered,
                real=eff_real, mesh_xy=self.mesh, eigh_plan=self.plans[family["name"]],
                column_extent=self.extent, logical_n=family["logical_n"],
                symmetric_complex=eff_sym,
                rank_hint=[self._ranks.get(p, 0) for p in real_parents],
                rounds=rounds)
            self._ranks.update(zip(real_parents, map(int, lines[family["name"]]["counts"])))
            if rounds_map is not None:
                rounds_map.update(zip(real_parents, rounds))
            del W, dW
        if rectangles is not None:
            for family in self.families:
                if family["cross"]:
                    line = lines[family["name"]]
                    line["cross"] = self._cross(family, rectangles, line["states"], mirror=False)
        return lines

    def mirror(self, sid, lines, operands):
        """The states at -z and -conj z from ``operands`` = [the minus-q partner W_q(-conj z),
        its dW/ds] (emptied, :meth:`_cut`)."""
        blocks, rectangles = self._cut(operands)
        for family in self.families:
            line = lines[family["name"]]
            partner = blocks.pop(family["name"])
            line["mirrors"] = line_sample_mirrors(line, partner, family["recipe"], sid=sid, mesh_xy=self.mesh)
            del partner
        if rectangles is not None:
            for family in self.families:
                if family["cross"]:
                    line = lines[family["name"]]
                    line["cross"] += self._cross(family, rectangles, line["mirrors"], mirror=True)

    def precompile_ahead(self):
        """Overlap line-selection rSVD XLA compilation with upstream bank GPU execution."""
        from jax.sharding import NamedSharding, PartitionSpec as P
        S = jax.ShapeDtypeStruct
        face_mode = self.execution == "face"
        n_batch = -(-self.nq // int(self.mesh.size)) * int(self.mesh.size) if self.execution == "local" else self.nq
        futures = []
        for family in self.families:
            n = int(family["rows"])
            cap = family["recipe"].get("line_direction_cap")
            ell_full = _rsvd_oversampled_rank(
                n, cap, mesh=self.mesh, face_mode=face_mode,
            )
            if ell_full is None:
                continue
            cap = int(cap)
            tau = float(family["recipe"]["direction_cutoff"])
            cert_floor = _rsvd_cert_floor_for_tau(tau)
            ladder = _rsvd_adaptive_ladder(n, cap, ell_full, mesh=self.mesh, face_mode=face_mode)
            ell = ladder[0]
            k_cert = (
                max(1, min(cap, ell - 1))
                if len(ladder) == 1
                else max(1, min(cap, _rung_cert_width(ell)))
            )
            if face_mode:
                if _should_use_distributed_rsvd_dilation(
                    1, ell,
                    room_bytes=getattr(self.plans[family["name"]], "budget_bytes", None),
                ):
                    continue
                sym_flags = (
                    tuple(dict.fromkeys(self.symmetric_complex))
                    if isinstance(self.symmetric_complex, tuple)
                    else (bool(self.symmetric_complex),)
                )
                sh = NamedSharding(self.mesh, P(None, "x", "y"))
                for sym_flag in sym_flags:
                    if sym_flag:
                        fn = _rsvd_face_kernel(
                            self.mesh, n, ell, k_cert=k_cert, cert_floor=cert_floor,
                            symmetric_complex=True,
                        )
                    else:
                        fn = _rsvd_face_kernel(self.mesh, n, ell, k_cert=k_cert, cert_floor=cert_floor)
                    f = _compile_ahead_once(fn, S((1, n, n), jnp.complex128, sharding=sh))
                    if f is not None:
                        futures.append(f)
            else:
                fn = _rsvd_batch_kernel(
                    self.mesh, n, ell, cap=k_cert,
                    tau=tau,
                    multiplet_tol=float(family["recipe"]["multiplet_relative_tolerance"]))
                sh = NamedSharding(self.mesh, P(("x", "y"), None, None))
                rep_sh = NamedSharding(self.mesh, P())
                f = _compile_ahead_once(
                    fn, S((n_batch, n, n), jnp.complex128, sharding=sh),
                    S((), jnp.int32, sharding=rep_sh))
                if f is not None:
                    futures.append(f)
        return futures

    def eigh_bytes(self):
        """The selection's eigh stack as it runs (eagerly, ``polar._direction_svd_kernel``): the
        route its own plan decides (``place``: the first attempt compiled, + the provider's
        query; route (c): its compiled chain), the largest family's, every parent at once on the
        local route, one on the face.  A failed check books its retry program when it runs."""
        import distrib_la
        if not hasattr(self, "_eigh_bytes"):
            depth = self.nq if self.execution == "local" else 1
            shapes = {f["name"]: (depth, f["rows"], f["rows"]) for f in self.families}
            routes = {k: self.plans[k].stack_route(s, np.complex128, traced=False) for k, s in shapes.items()}
            self._eigh_bytes = max(int(r.program_bytes) if r.program_bytes is not None else
                                   distrib_la.eigh_stack_proposal(self.mesh, shapes[k], np.complex128)
                                   for k, r in routes.items())
        return self._eigh_bytes

    def panel_fields(self, lines):
        """``(family, cross, fields)`` of every :attr:`to_face` call of one sample's panels."""
        for family in self.families:
            line = lines[family["name"]]
            states = line["states"] + list(line.get("mirrors", ()))
            yield family["name"], False, (states[0][1], *[a for st in states for a in st[2:]])
            if family["cross"]:
                yield family["name"], True, tuple(line["cross"])

    def panels(self, sid, lines, *, real_rows=None):
        """The bank write of one line sample: every family's face panels and counts."""
        keep = self.nq if real_rows is None else min(self.nq, int(real_rows))
        out = dict(sample=int(sid), panels={}, counts={}, cross={})
        for name, cross, fields in self.panel_fields(lines):
            arr = self.to_face(*fields)
            if keep < self.nq:
                trimmed = slice_q_span(arr, 0, keep, mesh_xy=self.mesh)
                safe_delete_owned(arr, trimmed)
                arr = trimmed
            out["cross" if cross else "panels"][name] = arr
        for family in self.families:
            out["counts"][family["name"]] = np.asarray(lines[family["name"]]["counts"][:keep], np.int64)
        if len(self.families) == 1 and "charge" in lines and "conj_q_mask" in lines["charge"]:
            mask_k = np.asarray(lines["charge"]["conj_q_mask"][:keep], dtype=bool)
            out["conj_q_mask"] = mask_k
            out["conjugate_direction"] = "conj_q" if (keep > 0 and bool(mask_k.all())) else "output"
        if not out["cross"]:
            out.pop("cross")
        return out


def charge_line_selection(meta, *, mesh_xy, ordered, execution, nq, eigh_backend, room=None,
                          symmetric_complex: bool | None = None):
    """The charge bank's one family: the packed centroid operator, its padding zeroed.

    Zeroing the padded centroid rows and columns is the reader's round trip
    pack(unpack(W)) of the stored sample, so selection sees the constructor's bits.
    """
    basis = meta.mu_basis
    mask = _padding_mask(mesh_xy, tuple(bool(v) for v in np.asarray(basis.active_mask)))
    move, _, _ = selection_layout(mesh_xy, execution, int(nq))
    trs_ok = (not bool(ordered)) and (getattr(meta, "trs_allowed", True) is not False)
    if symmetric_complex is None:
        # Every q-point on a grid with nkx, nky, nkz in {1, 2} satisfies q = -q (TRIM);
        # together with measured TRS (ordered=False), W_q(z)^T = W_q(z) holds strictly.
        all_trim = all(
            isinstance(getattr(meta, ax, None), (int, np.integer))
            and not isinstance(getattr(meta, ax, None), bool)
            and int(getattr(meta, ax)) in (1, 2)
            for ax in ("nkx", "nky", "nkz")
        )
        sym_cpx = trs_ok and all_trim
    elif not trs_ok:
        sym_cpx = False
    elif isinstance(symmetric_complex, (tuple, list, np.ndarray)):
        sym_cpx = symmetric_complex
    else:
        sym_cpx = bool(symmetric_complex)
    # The one-sample stack [B, n, n] itself (no sample axis, so no copy of it; ``_select``).
    return LineSelection([dict(name="charge", index=0, recipe=meta.tangential_recipe,
                               logical_n=int(meta.n_rmu), rows=int(basis.n_packed), cross=False)],
                         lambda value, _: move(mask(value)),
                         mesh_xy=mesh_xy, ordered=ordered, execution=execution, nq=nq,
                         eigh_backend=eigh_backend, room=room, symmetric_complex=sym_cpx)


@lru_cache(maxsize=None)
def _padding_mask(mesh, active):
    # Elementwise, so the output keeps the input's layout: a face stack, or
    # a stack the Dyson pair left in the batch layout.
    keep = np.asarray(active)

    def apply_mask(a):
        return jnp.where(jnp.asarray(keep)[:, None] & jnp.asarray(keep)[None, :], a, 0)
    # In place: the selection owns the pair it is given (``LineSelection._cut``).
    return jax.jit(apply_mask, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _line_panel_conj_select(mesh_xy, is_face: bool):
    """Cached ``jnp.where(mask, jnp.conj(q), o)`` avoiding eager jit_conj/jit_where."""
    from jax import shard_map
    data_spec = P(None, "x", "y") if is_face else P(("x", "y"), None, None)
    mask_spec = P() if is_face else P(("x", "y"), None, None)

    def _select_conj_q(q, o, mask):
        return jnp.where(mask, jnp.conj(q), o)

    return jax.jit(
        shard_map(
            _select_conj_q, mesh=mesh_xy,
            in_specs=(data_spec, data_spec, mask_spec),
            out_specs=data_spec, check_vma=False,
        ),
        out_shardings=NamedSharding(mesh_xy, data_spec),
    )


def line_panel_states(panels, counts, recipe, *, sid, ordered, mesh_xy,
                      conjugate_direction: str = "output",
                      conj_q_mask=None):
    """States of one stored line sample, in ``select_round_states`` order.

    ``panels`` [B, 1+2S, n, r] (``line_panels``), ``counts`` int [B]. Returns
    ``(originals, mirrors, widths)``: originals at z (s = z^2 on the TRS route)
    and conj z.  By default (``conjugate_direction == 'output'``), the conj z
    state's direction is ``O = W(z) Q`` (exact Bloch phase ``e^{+iq.r}`` and
    left singular subspace at non-TRIM q); when ``conjugate_direction == 'conj_q'``
    or for parent slots flagged ``True`` in ``conj_q_mask`` (exact transpose-symmetric
    TRIM q), the conj z state's direction is ``conj(Q)``, guaranteeing machine-
    precision TRIM reciprocity for any orthonormal direction subspace ``Q``.
    """
    is_face = is_face_stack(panels)
    k = _round_kernels(mesh_xy, "face" if is_face else "batch")
    field = k.columns(int(panels.shape[1]))(panels)
    z = _sample_point(recipe, sid)
    s = z if ordered else z ** 2
    q, o = field[0], field[1]
    mask_spec = P() if is_face else P(("x", "y"), None, None)
    if conj_q_mask is not None:
        m_bool = np.asarray(conj_q_mask, dtype=bool).reshape(-1)
        if not bool(m_bool.any()):
            q2 = o
        else:
            m_dev = device_put_process_local_cached(
                np.ascontiguousarray(m_bool.reshape(-1, 1, 1)),
                NamedSharding(mesh_xy, mask_spec),
            )
            q2 = _line_panel_conj_select(mesh_xy, is_face)(q, o, m_dev)
    elif conjugate_direction == "conj_q":
        m_dev = device_put_process_local_cached(
            np.ones((int(q.shape[0]), 1, 1), dtype=bool),
            NamedSharding(mesh_xy, mask_spec),
        )
        q2 = _line_panel_conj_select(mesh_xy, is_face)(q, o, m_dev)
    else:
        q2 = o
    originals = [(s, q, o, field[2]), (s.conjugate(), q2, field[3], field[4])]
    mirrors = ([(-s, q, field[5], field[6]), (-s.conjugate(), q2, field[7], field[8])]
               if ordered else [])
    return originals, mirrors, tuple(int(c) for c in counts)


def _face_rel_err_local(a, b):
    """Exact distributed ``max_q ||a - b||_F / max(||a||_F, tiny)`` inside an ``('x', 'y')`` ``shard_map``."""
    diff = a - b
    num2 = ordered_psum(jnp.sum(jnp.real(diff * jnp.conj(diff)), axis=(-2, -1)), ("x", "y"))
    den2 = ordered_psum(jnp.sum(jnp.real(a * jnp.conj(a)), axis=(-2, -1)), ("x", "y"))
    tiny = jnp.finfo(jnp.float64).tiny
    return jnp.max(jnp.sqrt(num2) / jnp.maximum(jnp.sqrt(den2), tiny))


@lru_cache(maxsize=8)
def _certify_trim_face_programs(mesh):
    """Cached ``shard_map`` programs for ``certify_trim_line_pair`` (zero eager FACE ops or replication)."""
    from jax import shard_map
    face_spec, rep_spec = P(None, "x", "y"), P()
    face_sh, rep_sh = NamedSharding(mesh, face_spec), NamedSharding(mesh, rep_spec)

    def _direct_local(q0, o0, d0, q1, o1, d1):
        q0_c, o0_c, d0_c = jnp.conj(q0), jnp.conj(o0), jnp.conj(d0)
        err = jnp.maximum(
            _face_rel_err_local(q1, q0_c),
            jnp.maximum(_face_rel_err_local(o1, o0_c), _face_rel_err_local(d1, d0_c)),
        )
        return q0_c, o0_c, d0_c, err

    def _takagi_local(q1, o0, o0_hat, o1, o1_hat, d1, d1_hat):
        return jnp.maximum(
            _face_rel_err_local(q1, o0),
            jnp.maximum(
                _face_rel_err_local(o0, o0_hat),
                jnp.maximum(_face_rel_err_local(o1, o1_hat), _face_rel_err_local(d1, d1_hat)),
            ),
        )

    direct_fn = jax.jit(
        shard_map(
            _direct_local, mesh=mesh, in_specs=(face_spec,) * 6,
            out_specs=(face_spec, face_spec, face_spec, rep_spec), check_vma=False,
        ),
        out_shardings=(face_sh, face_sh, face_sh, rep_sh),
    )
    takagi_err_fn = jax.jit(
        shard_map(
            _takagi_local, mesh=mesh, in_specs=(face_spec,) * 7,
            out_specs=rep_spec, check_vma=False,
        ),
        out_shardings=rep_sh,
    )
    return direct_fn, takagi_err_fn


def certify_trim_line_pair(state0, state1, *, mesh_xy=None, tol: float = 1e-10):
    """Self-certify complex-symmetric TRIM pairing for ``(state0, state1)`` at ``(s, s*)``.

    Returns ``(ok, paired_state1)`` where ``paired_state1 = (s*, conj(Q), conj(O0), conj(D0))``
    when either ``state1`` already equals ``conj(state0)`` OR Takagi complex symmetry
    (``O0 = conj(Q) C``, ``O1 = conj(O0) C``, ``D1 = conj(D0) C`` with ``C = Q^T O0``)
    is certified to ``tol``; otherwise returns ``(False, state1)`` untouched.
    """
    s0, q0, o0, d0 = state0
    s1, q1, o1, d1 = state1
    s0_c, s1_c = complex(s0), complex(s1)
    if s0_c.imag == 0.0 or abs(s1_c - s0_c.conjugate()) > 1e-12 * max(1.0, abs(s0_c)):
        return False, state1
    if q0.shape != q1.shape:
        return False, state1

    is_face = mesh_xy is not None and is_face_stack(q0)
    if is_face:
        from gw.tangential_execution import face_matmul
        mm = face_matmul(mesh_xy)
        direct_fn, takagi_err_fn = _certify_trim_face_programs(mesh_xy)
        q0_c, o0_c, d0_c, direct_err = direct_fn(q0, o0, d0, q1, o1, d1)
    else:
        from gw.tangential_local import _mm as mm

        def _rel_err(a, b):
            num = jnp.linalg.norm(a - b, axis=(-2, -1))
            den = jnp.maximum(jnp.linalg.norm(a, axis=(-2, -1)), jnp.finfo(jnp.float64).tiny)
            return jnp.max(num / den)

        q0_c, o0_c, d0_c = jnp.conj(q0), jnp.conj(o0), jnp.conj(d0)
        direct_err = jnp.maximum(
            _rel_err(q1, q0_c),
            jnp.maximum(_rel_err(o1, o0_c), _rel_err(d1, d0_c)),
        )
    if float(jax.device_get(direct_err)) <= float(tol):
        return True, (s1, q0_c, o0_c, d0_c)

    # Takagi check for legacy conj-state convention Q1 = O0 = W(s) Q0:
    # W^T = W => O0 in span(conj(Q0)) with C = Q0^T O0 = conj(Q0)^H O0,
    # O1 = W(s)^H O0 = conj(W(s) Q0) C = conj(O0) C, and D1 = conj(D0) C.
    c_mat = mm(q0_c, o0, transa="C")
    o0_hat, o1_hat, d1_hat = mm(q0_c, c_mat), mm(o0_c, c_mat), mm(d0_c, c_mat)
    if is_face:
        takagi_err = takagi_err_fn(q1, o0, o0_hat, o1, o1_hat, d1, d1_hat)
    else:
        takagi_err = jnp.maximum(
            _rel_err(q1, o0),
            jnp.maximum(
                _rel_err(o0, o0_hat),
                jnp.maximum(_rel_err(o1, o1_hat), _rel_err(d1, d1_hat)),
            ),
        )
    ok_takagi = float(jax.device_get(takagi_err)) <= float(tol)
    safe_delete(c_mat, o0_hat, o1_hat, d1_hat)
    if ok_takagi:
        return True, (s1, q0_c, o0_c, d0_c)
    safe_delete(q0_c, o0_c, d0_c)
    return False, state1


def select_round_states(samples, recipe, *, sample_ids, real, mesh_xy, eigh_plan,
                        column_extent, logical_n, ordered=False, line_states=None,
                        symmetric_complex=False):
    """Directions, outputs and actions of one round of parents, batched per role (SP 3, SP 13).

    ``samples`` holds ``Wc``/``dWc_ds`` of the dense fitted samples ``sample_ids``
    as [P,S,n,n] in local batch layout (rank r owns round slot r), or
    [b,S,n_X,n_Y] in face layout. Local slots ``>= real`` are synthetic.
    ``line_states`` maps every line-panel sample id (Re z != 0) to its stored
    states (``line_panel_states``): the producer selected them from that
    sample alone with the rule below. The dense samples select here: line
    supports on the imaginary axis the right singular vectors (cutoff,
    per-support cap), imaginary supports the leading eigenvectors of -Herm W,
    each role in ONE batched call over the round's [slot x sample] stack; only
    spectra cross the host. States follow the per-sample order of the paired
    layout (``_sample_states``); after all originals the ordered mirror states
    X(-node) on the same directions (``_mirror_states``).

    Returns ``(states, counts, roles)``: panels [P,n,r] in local batch layout
    or [b,n_X,r_Y] in face layout, replicated counts int [P,A], and per-slot
    role records.
    """
    W, dW = samples["Wc"], samples["dWc_ds"]
    k = _round_kernels(eigh_plan.mesh, "face" if is_face_stack(W) else "batch")
    ranks = int(W.shape[0])
    line_states = {} if line_states is None else line_states
    index = {int(sid): i for i, sid in enumerate(sample_ids)}
    entries = _role_entries(recipe)
    if any(sid not in index and sid not in line_states for sid, _ in entries):
        raise ValueError("GATE tangential_sample_identity: a fitted sample is neither dense nor a stored line sample")
    points = sample_points(mesh_xy, recipe)
    kinds = {kind: [(sid, label) for sid, label in entries
                    if sid not in line_states and label.split(":", 1)[0] == kind]
             for kind in ("line", "imaginary")}
    selected = {kind: _select(k, W, kinds[kind], kind, index, recipe, real=real, eigh_plan=eigh_plan,
                              column_extent=column_extent, logical_n=logical_n)
                for kind in kinds if kinds[kind]}
    prepared = _prepare_partners(k, W, dW, recipe, kinds, selected, index, real=real, ordered=ordered,
                                 eigh_plan=eigh_plan, column_extent=column_extent,
                                 logical_n=logical_n, mesh_xy=mesh_xy, line_states=line_states, points=points)
    states, counts, records, mirrors, mirror_counts, mirror_records = [], [], [], [], [], []
    for sid in (int(i) for i in recipe["fit_ids"]):
        labels = [label for s, label in entries if s == sid]
        if sid in line_states:
            originals, mirrored, widths = line_states[sid]
            for label in labels:
                states += originals
                counts += [widths] * len(originals)
                records += [(sid, label, i == 1) for i in range(len(originals))]
                mirrors += mirrored
                mirror_counts += [widths] * len(mirrored)
                mirror_records += [(sid, label, i == 1) for i in range(len(mirrored))]
            continue
        z, j, jz = _sample_point(recipe, sid), device_index(mesh_xy, index[sid]), device_index(mesh_xy, sid)
        sample_states, sample_flags, sample_counts, sample_records = [], [], [], []
        for kind in ("line", "imaginary"):
            for e, (esid, label) in enumerate(kinds[kind]):
                if esid != sid:
                    continue
                q_all, values = selected[kind]
                direction = k.column(q_all, device_index(mesh_xy, e))
                widths = tuple(int(row[e].size) for row in values)
                if any(w < 1 or w > logical_n for w in widths[:real]):
                    raise ValueError(f"GATE tangential_directions: got: ranks {widths[:real]}; want: 1..{logical_n}; why: empty or padded physical direction set")
                new, flags, new_counts = _sample_states(
                    k, W, dW, j, z, kind, direction, widths, recipe, ordered=ordered, real=real,
                    eigh_plan=eigh_plan, column_extent=column_extent,
                    prepared=prepared.get((kind, e)), points=points, jz=jz,
                    symmetric_complex=(False if ordered else symmetric_complex))
                sample_states += new
                sample_flags += flags
                sample_counts += new_counts
                sample_records += [(sid, label, flag) for flag in flags]
        states += sample_states
        counts += sample_counts
        records += sample_records
        if ordered and sample_states:
            mirrors += _mirror_states(k, sample_states, sample_flags, z, W=W, dW=dW, j=j, mesh_xy=mesh_xy,
                                      points=points, jz=jz)
            mirror_counts += sample_counts
            mirror_records += sample_records
    roles = _roles(records, counts, ranks, column_extent)
    if ordered:
        mirror_roles = _roles(mirror_records, mirror_counts, ranks, column_extent, mirror=True)
        states, counts = states + mirrors, counts + mirror_counts
        roles = [row + mirror_row for row, mirror_row in zip(roles, mirror_roles)]
    return states, np.asarray(counts, dtype=np.int64).T, roles


def _prepare_partners(k, W, dW, recipe, kinds, selected, index, *, real, ordered, eigh_plan,
                      column_extent, logical_n, mesh_xy, line_states, points):
    """Every partner-taking role's original state and partner directions, for the whole round.

    The roles are independent (each reads its own sample of W), so their partner
    eigensystems are solved together (:func:`_round_partner_directions_many`): two
    batched eighs of [slot x role] stacks per round instead of two per role. The
    original states are those :func:`_sample_states` forms (same programs, same
    operands). Returns ``{(kind, entry): (state, (directions, widths))}``.
    """
    jobs = []
    for sid in (int(i) for i in recipe["fit_ids"]):
        if sid in line_states:
            continue
        z = _sample_point(recipe, sid)
        for kind in ("line", "imaginary"):
            for e, (esid, _) in enumerate(kinds[kind]):
                if esid != sid or not _needs_partner(z, kind, ordered=ordered):
                    continue
                q_all, values = selected[kind]
                direction = k.column(q_all, device_index(mesh_xy, e))
                widths = tuple(int(row[e].size) for row in values)
                if any(w < 1 or w > logical_n for w in widths[:real]):
                    raise ValueError(f"GATE tangential_directions: got: ranks {widths[:real]}; want: 1..{logical_n}; why: empty or padded physical direction set")
                s = z if ordered else z ** 2
                output, action = k.act(False, (2, False) if ordered else None)(
                    W, dW, device_index(mesh_xy, index[sid]), direction, points, device_index(mesh_xy, sid))
                jobs.append(((kind, e), (s, direction, output, action)))
    if not jobs:
        return {}
    partners = _round_partner_directions_many(
        [(st[1], st[2]) for _, st in jobs], recipe["direction_cutoff"], real=real, kernels=k,
        eigh_plan=eigh_plan, column_extent=column_extent, tol=recipe["multiplet_relative_tolerance"])
    return {key: (state, partner) for (key, state), partner in zip(jobs, partners)}


@lru_cache(maxsize=32)
def _partner_dedupe_batch_kernel(mesh, n: int, r: int, dtype_name: str = "complex128"):
    """Thin-basis O(b n r^2 + b r^3) batch-layout partner dedupe (zero [b, n, n] matrices)."""
    del n, r, dtype_name
    from jax import shard_map
    py = int(mesh.shape["y"])
    batch = P(("x", "y"), None, None)
    rep = NamedSharding(mesh, P())
    out_u = NamedSharding(mesh, batch)

    def _local(q_loc, o_loc, real_rows):
        local_b = int(q_loc.shape[0])
        rank = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
        live = (rank * local_b + jnp.arange(local_b)) < real_rows
        q = jnp.where(live[:, None, None], q_loc, jnp.zeros((), q_loc.dtype))
        o = jnp.where(live[:, None, None], o_loc, jnp.zeros((), o_loc.dtype))
        oh_o = jnp.matmul(jnp.conj(jnp.swapaxes(o, -1, -2)), o)
        g_top = 0.5 * (oh_o + jnp.conj(jnp.swapaxes(oh_o, -1, -2)))
        lam_top_asc, _ = distrib_la.checked_local_eigh(g_top)
        lam_top_max = lam_top_asc[:, -1]

        qh_o = jnp.matmul(jnp.conj(jnp.swapaxes(q, -1, -2)), o)
        rest = o - jnp.matmul(q, qh_o)
        q_r, r_r = distrib_la.batched_chol_qr2(rest, return_r=True)
        rr_h = jnp.matmul(r_r, jnp.conj(jnp.swapaxes(r_r, -1, -2)))
        h_r = 0.5 * (rr_h + jnp.conj(jnp.swapaxes(rr_h, -1, -2)))
        lam_asc, w_asc = distrib_la.checked_local_eigh(h_r)
        lam_desc = lam_asc[:, ::-1]
        w_desc = w_asc[:, :, ::-1]
        u_loc = jnp.matmul(q_r, w_desc)

        ok_loc = (~live) | (
            jnp.isfinite(lam_top_max)
            & jnp.all(jnp.isfinite(lam_desc), axis=-1)
            & jnp.all(jnp.isfinite(u_loc), axis=(-2, -1))
        )
        lam_top_max = jnp.where(live, lam_top_max, 0.0)
        lam_desc = jnp.where(live[:, None], lam_desc, 0.0)
        u_loc = jnp.where(live[:, None, None], u_loc, jnp.zeros((), u_loc.dtype))
        top_all = jax.lax.all_gather(lam_top_max, ("x", "y"), axis=0, tiled=True)
        lam_all = jax.lax.all_gather(lam_desc, ("x", "y"), axis=0, tiled=True)
        ok_all = jax.lax.all_gather(ok_loc, ("x", "y"), axis=0, tiled=True)
        return top_all, lam_all, u_loc, ok_all

    mapped = shard_map(
        _local, mesh=mesh, in_specs=(batch, batch, P()), out_specs=(P(), P(), batch, P()),
        check_vma=False,
    )
    return jax.jit(mapped, out_shardings=(rep, rep, out_u, rep))


@lru_cache(maxsize=32)
def _partner_dedupe_face_kernel(mesh, n: int, r: int, dtype_name: str = "complex128"):
    """Thin-basis O(b n r^2 + b r^3) face-layout partner dedupe (zero [b, n, n] matrices)."""
    del n, dtype_name
    from jax import shard_map
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    r = int(r)
    rl, cl = r // px, r // py
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    mm = lambda a, b, **kw: distrib_la.matmul(
        a, b, mesh=mesh, backend="distributed", batched_route="auto", **kw
    )

    _gather_fn = shard_map(
        partial(_rsvd_face_gather_small, ell=r),
        mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
    )
    _tile_fn = shard_map(
        partial(_rsvd_face_tile_small, rl=rl, cl=cl),
        mesh=mesh, in_specs=(P(),), out_specs=P(None, "x", "y"), check_vma=False,
    )
    _eigh_fn = shard_map(
        partial(_solve_eigh_r0_bcast, px=px, py=py),
        mesh=mesh, in_specs=(P(),), out_specs=(P(), P()), check_vma=False,
    )
    _fin_fn = shard_map(
        _rsvd_face_finite_local, mesh=mesh, in_specs=(P(None, "x", "y"),), out_specs=P(), check_vma=False,
    )
    _agree_pmin = _rsvd_agree_bool_fn(mesh)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(rep, rep, face, rep))
    def _run(q, o):
        g_top = _gather_fn(mm(o, o, transa="C"))
        g_top = 0.5 * (g_top + jnp.conj(jnp.swapaxes(g_top, -1, -2)))
        lam_top_asc, _ = _eigh_fn(g_top)
        lam_top_max = lam_top_asc[:, -1]

        rest = o - mm(q, mm(q, o, transa="C"))
        q_r = distrib_la.face_chol_qr2(rest, mesh, fallback_eigh=True, shifted=True)
        r_r = _gather_fn(mm(q_r, rest, transa="C"))
        rr_h = jnp.matmul(r_r, jnp.conj(jnp.swapaxes(r_r, -1, -2)))
        h_r = 0.5 * (rr_h + jnp.conj(jnp.swapaxes(rr_h, -1, -2)))
        lam_asc, w_asc = _eigh_fn(h_r)
        lam_desc = lam_asc[:, ::-1]
        w_desc = w_asc[:, :, ::-1]
        u_face = mm(q_r, _tile_fn(w_desc))
        ok = (
            jnp.isfinite(lam_top_max)
            & jnp.all(jnp.isfinite(lam_desc), axis=-1)
            & _fin_fn(u_face)
        )
        return lam_top_max, lam_desc, u_face, _agree_pmin(ok)

    return _run


def _try_thin_partner_directions(q, output, cutoff, *, real, eigh_plan, column_extent, tol):
    """Exact thin-basis ``O(b n r^2 + b r^3)`` partner dedupe; returns ``None`` to fall back."""
    from gw.tangential_execution import is_face
    if (isinstance(q, jax.core.Tracer) or isinstance(output, jax.core.Tracer)
            or q.ndim != 3 or output.ndim != 3 or q.shape != output.shape
            or q.dtype not in (jnp.complex128, jnp.float64) or output.dtype != q.dtype):
        return None
    b, n, r = (int(d) for d in q.shape)
    if (r < 1 or r > n // 2 or n < 2
            or not (math.isfinite(float(cutoff)) and float(cutoff) >= 0.0)
            or not (math.isfinite(float(tol)) and 0.0 <= float(tol) < 1.0)):
        return None
    mesh = eigh_plan.mesh
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py
    face_mode = is_face(q)
    if face_mode:
        if px != py or (n % px) or (r % px) or r > 2560:
            return None
        face_sh = NamedSharding(mesh, P(None, "x", "y"))
        if not (isinstance(q.sharding, NamedSharding) and q.sharding.is_equivalent_to(face_sh, 3)
                and isinstance(output.sharding, NamedSharding) and output.sharding.is_equivalent_to(face_sh, 3)):
            return None
        itemsize = int(jnp.dtype(q.dtype).itemsize)
        eff_room = _resolve_rep_eigh_room(getattr(eigh_plan, "budget_bytes", None), use_live_room=True)
        if eff_room is not None and 10 * itemsize * b * r * r > max(64 << 20, int(0.15 * eff_room)):
            return None
        top_dev, lam_dev, u_dev, ok_dev = _partner_dedupe_face_kernel(
            mesh, n, r, str(np.dtype(q.dtype))
        )(q, output)
    else:
        if b % ndev != 0:
            return None
        batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
        if not (isinstance(q.sharding, NamedSharding) and q.sharding.is_equivalent_to(batch_sh, 3)
                and isinstance(output.sharding, NamedSharding) and output.sharding.is_equivalent_to(batch_sh, 3)):
            return None
        top_dev, lam_dev, u_dev, ok_dev = _partner_dedupe_batch_kernel(
            mesh, n, r, str(np.dtype(q.dtype))
        )(q, output, device_index(mesh, int(real)))

    top_h, lam_h, ok_h = jax.device_get((top_dev, lam_dev, ok_dev))
    top_h = np.asarray(top_h, dtype=np.float64).reshape(-1)
    lam_h = np.asarray(lam_h, dtype=np.float64).reshape((b, r))
    ok_h = np.asarray(ok_h, dtype=bool).reshape(-1)
    if not np.all(ok_h) or not np.all(np.isfinite(top_h)) or not np.all(np.isfinite(lam_h)):
        safe_delete(u_dev)
        return None
    thresh_mult = float(cutoff) ** 2
    n_live = min(b, int(real))
    counts: list[int] = []
    for i in range(b):
        if i >= n_live:
            counts.append(0)
            continue
        t_i = float(top_h[i])
        row = lam_h[i]
        # Preserve leading_eigenvectors_above GATE partner_cut_check_cover when perp > top.
        if t_i > 0.0 and float(row[0]) > (1.0 + 1e-6) * t_i:
            safe_delete(u_dev)
            return None
        if t_i <= 0.0:
            if float(row[0]) > 0.0:
                safe_delete(u_dev)
                return None
            counts.append(0)
            continue
        above = int(np.count_nonzero(row > thresh_mult * t_i))
        c = _close_hermitian_cut(row, above, float(tol))
        counts.append(int(c))
    counts_t = tuple(counts)
    largest = max(counts_t) if counts_t else 0
    if largest == 0:
        safe_delete(u_dev)
        return _times_zero(q), counts_t
    ext = int(column_extent(largest))
    if ext < largest or ext < 1 or (face_mode and ext % py != 0):
        safe_delete(u_dev)
        return None
    target = max(ext, r)
    if target < largest or (face_mode and target % py != 0):
        safe_delete(u_dev)
        return None
    from common.collectives import device_put_process_local
    counts_dev = device_put_process_local(np.asarray(counts_t, dtype=np.int64), NamedSharding(mesh, P()))
    if face_mode:
        q_out = _rsvd_select_face_columns(mesh, target)(u_dev, counts_dev)
    else:
        q_out = _rsvd_select_batch_columns(mesh, target, 3)(u_dev, counts_dev)
    safe_delete_owned(u_dev, q_out)
    return q_out, counts_t


def _round_partner_directions_many(pairs, cutoff, *, real, kernels, eigh_plan, column_extent, tol):
    """:func:`_round_partner_directions` of several (Q, O) pairs, each result the same arrays."""
    from gw.tangential_execution import is_face
    from gw.tangential_local import _pad_columns
    count = len(pairs)
    if count >= 1 and all(
        not isinstance(q, jax.core.Tracer) and q.ndim == 3 and int(q.shape[-1]) <= int(q.shape[-2]) // 2
        for q, _ in pairs
    ):
        return [_round_partner_directions(q, o, cutoff, real=real, kernels=kernels, eigh_plan=eigh_plan,
                                          column_extent=column_extent, tol=tol) for q, o in pairs]
    if (count < 2 or any(is_face(q) for q, _ in pairs)
            or len({(tuple(q.shape), tuple(o.shape)) for q, o in pairs}) != 1):
        return [_round_partner_directions(q, o, cutoff, real=real, kernels=kernels, eigh_plan=eigh_plan,
                                          column_extent=column_extent, tol=tol) for q, o in pairs]
    slots = int(pairs[0][0].shape[0])
    rows = int(real) * count                    # slot-major: slots >= real are synthetic rows
    dedupe = [kernels.dedupe(q, o) for q, o in pairs]
    top = kernels.interleave(count)(*(t for t, _ in dedupe))
    perp = kernels.interleave(count)(*(p for _, p in dedupe))
    del dedupe
    # Both eighs, the cut against each row's largest top eigenvalue and the
    # multiplet closure in one service call; the host reads only the counts.
    kept_directions, sizes = distrib_la.leading_eigenvectors_above(
        perp, top, cutoff, real=rows, eigh_plan=eigh_plan, column_extent=column_extent,
        multiplet_tol=tol, real_rows=rows)
    del top, perp
    per_pair = [tuple(sizes[s * count + e] for s in range(slots)) for e in range(count)]
    if kept_directions is None:
        return [(_times_zero(q), c) for (q, _), c in zip(pairs, per_pair)]
    out = []
    for e, (part, (q, _)) in enumerate(zip(kernels.deinterleave(count)(kept_directions), pairs)):
        if max(per_pair[e]) == 0:
            out.append((_times_zero(q), per_pair[e]))
            continue
        widths = tuple(sizes[s * count + e] for s in range(slots))
        target = max(int(column_extent(max(widths))), int(q.shape[-1]))
        if target < int(part.shape[-1]):
            part = _cut_columns(part.sharding, target)(part)
        elif target > int(part.shape[-1]):
            part = _pad_columns(part.sharding, tuple(part.shape), target)(part)
        out.append((part, widths))
    return out


@lru_cache(maxsize=1)
def _times_zero_jit():
    def _zero_mul(a):
        return a * 0
    return jax.jit(_zero_mul)


def _times_zero(a):
    """``a * 0`` on device: the zero is a compiled constant, not an eager host scalar (same values)."""
    return _times_zero_jit()(a)


@lru_cache(maxsize=None)
def _cut_columns(sharding, width):
    """The leading ``width`` columns of a stack (its zero tail dropped), on its own sharding."""
    def cut_cols(a):
        return a[..., :width]
    return jax.jit(cut_cols, out_shardings=sharding)


def _round_partner_directions(q, output, cutoff, *, real, kernels, eigh_plan, column_extent, tol):
    """Partner directions of O = W Q orthogonal to Q above the direction cutoff, per slot.

    For a role whose conjugate node brings no new tangent under time reversal
    (imaginary z, or Re z = 0), O lies in span(Q) on time-reversal-symmetric data.
    The component of O outside span(Q) is rank-revealed against the largest
    singular value of O with the line cutoff; on a magnet the survivors carry the
    odd channel. Each slot keeps its own count (0 allowed); only spectra cross the
    host. Returns (directions [P, n, r], widths) on Q's own carrier r in every
    round, empty slots included, so a round's state list and panel widths (and
    every program keyed on them) repeat from round to round.
    """
    thin = _try_thin_partner_directions(
        q, output, cutoff, real=real, eigh_plan=eigh_plan, column_extent=column_extent, tol=tol
    )
    if thin is not None:
        return thin
    from gw.tangential_execution import is_face
    spectral_rows = None if is_face(q) else real
    top, perp = kernels.dedupe(q, output)
    directions, counts = distrib_la.leading_eigenvectors_above(
        perp, top, cutoff, real=real, eigh_plan=eigh_plan, column_extent=column_extent,
        multiplet_tol=tol, real_rows=spectral_rows)
    if directions is None:
        return _times_zero(q), counts
    from gw.tangential_local import _pad_columns
    if directions.shape[-1] < q.shape[-1]:
        directions = _pad_columns(directions.sharding, directions.shape, int(q.shape[-1]))(directions)
    return directions, counts


def _model_diagnostics(model, moments, infinity_directions, *, matmul):
    """Compare M1=bb.H/2 and M3=b Lambda b.H/2 with physical moments.

    Factors are [b,n,K], moments [b,n,n], and infinity directions [b,n,r],
    in their existing face layouts. The loop selects from the two resident
    moments without stacking dense matrices; only [2,b] scalar defects are
    stacked. The caller compiles this stage with its accounted service GEMM.
    """
    b, poles, _ = model

    def moment_defect(third):
        target = jax.lax.cond(third, lambda: moments["M3"],
                              lambda: moments["M1"])
        weighted = jax.lax.cond(third, lambda: b * poles[:, None, :],
                                lambda: b)
        value = matmul(weighted, b, transb="C") / 2
        defect = target - value
        projected = matmul(infinity_directions,
                           matmul(defect, infinity_directions), transa="C")
        projected_target = matmul(infinity_directions,
                                  matmul(target, infinity_directions), transa="C")
        norm = jnp.linalg.norm(target, axis=(-2, -1))
        projected_norm = jnp.linalg.norm(projected_target, axis=(-2, -1))
        return (jnp.linalg.norm(defect, axis=(-2, -1)) / norm,
                jnp.linalg.norm(projected, axis=(-2, -1)) / projected_norm)

    full, projected = jax.lax.map(moment_defect, jnp.asarray([False, True]))
    return {
        "M1": {"full_relative": full[0], "original_infinity_relative": projected[0]},
        "M3": {"full_relative": full[1], "original_infinity_relative": projected[1]},
    }
