"""LocalFourierPlan: one local separable DFT with restricted per-axis supports.

The plan computes, on one device and in the caller's precision,

    y = R_out · F_{s,norm} · E_in · x,

where ``F_{s,norm}`` is exactly ``jnp.fft.fftn`` (``sign=-1``) or
``jnp.fft.ifftn`` (``sign=+1``) over ``axes`` with ``jnp.fft``'s ``norm``
meaning for that direction.  ``E_in`` embeds a compact input: on an axis with
``in_support[ax] = idx`` (length ``K``), ``x`` has extent ``K`` and
``x[..., k, ...]`` sits at full-grid index ``idx[k] mod N``; every other index
is zero.  ``R_out`` restricts the output: on an axis with
``out_support[ax] = idx'`` (length ``K'``), ``y[..., k', ...]`` is the full
result at index ``idx'[k'] mod N``.  Supports are separable (one index set per
axis); a sphere or disk enters through its tight bounding box, the product of
its per-axis projections, which costs ~3 % more line work than exact sphere
pruning and keeps every stage a regular batched operation.

Each axis is one stage, a GEMM with a Fourier matrix stored in the plan,

    A_ax[j', j] = scale_ax · exp(sign · 2πi · (idx'[j'] · idx[j] mod N) / N),

or an FFT.  The integer phase ``idx'·idx mod N`` is reduced exactly before the
float64 exponential.  The GEMM does the embedding, transform and restriction
in one pass; it is chosen when ``N`` lies in the device's measured GEMM range
(:data:`GEMM_CROSSOVER`, separately for full and supported axes; a supported
axis also needs ``n_in·n_out/N² ≤`` the row's bound).
FFT axes go to one ``fft_helpers.local_fftn3``/``local_ifftn3`` call (a single
multidimensional ``jnp.fft`` transform, so the library keeps its
multidimensional algorithm), preceded by one gather per embedded axis
(``take(mode='fill')``: the full axis reads zero off the support) and followed
by one take per restricted axis.  Stages run in increasing ``n_out/n_in``
order: shrinking GEMMs first, the FFT group next, expanding GEMMs last, so the
array is as small as possible at every stage.

The crossover table is a deterministic function of ``device_kind``: every rank
builds the same plan and there is no runtime autotune.  An unknown device kind
(and CPU) uses the FFT on every axis, so the O(N log N) scaling is kept
everywhere; a GEMM replaces an FFT only on axes whose length is a measured,
bounded constant.

The matrices are numpy arrays owned by the plan.  Under ``jit`` or inside a
``shard_map`` body they become constants of the executable; they are never
rebuilt per call.

A plane read from a cylinder (``in_gather=(plane_from_col, n_col)``, 2-D,
forward, ``norm='backward'``) is not separable: ``x (..., n_col)`` holds the
occupied cells of the ``(n_b, n_c)`` plane, ``plane_from_col[cell]`` the
column of each cell (``n_col`` on an empty one), and the plan returns
``fftn(take(x, plane_from_col, mode='fill').reshape(..., n_b, n_c))``.  It is
served by :func:`ffi.fft.make_plane_fft_gather`: the cuFFTDx gather-on-load
kernel on CUDA when it serves the plane (the zero plane is never written),
else the static-run concatenate + one 2-D FFT.  ``plan(Fa, start, size)``
reads the planes ``[start, start + size)`` of axis 1 of ``Fa`` in place.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Mapping

import numpy as np
import jax
import jax.numpy as jnp

from common.fft_helpers import local_fftn3, local_ifftn3


# Per ``device_kind`` prefix: the axis lengths ``N`` at which the stored-matrix
# GEMM beats the library FFT, for a full N→N axis and for an axis with a
# support (whose FFT arm pays the embedding gather or the restriction take).
# A missing device, or an ``N`` outside the range, means FFT.
#
# A100, complex128, measured through the CUDA leg (one custom call): a batched
# cuFFT costs about one HBM pass for every N in 2..256, and the Fourier ZGEMMs
# (DMMA tensor cores, ~7 TFLOP/s at K ≈ 27–40) cost more than a pass, so a full
# axis never takes the GEMM (1-D 1.14–6.1× at 1e3–1e5 lines, 2-D/3-D grids 1.2–82×).  A supported
# axis's FFT arm pays the zero-fill embed, the transform and the restriction;
# the GEMM does all three in one pass: one way 0.50–0.82 and round trip
# 0.45–0.87 of the FFT arm on 16³–64³ and 32²–64² boxes (larger boxes N > 64
# take staged pruned 1-D cuFFT / 2-D cuFFT).  12³ loses (1.16: launch-bound batched GEMMs),
# hence the floor at 16.
#
# A supported axis also needs a small support.  The GEMM costs K = n_in·n_out/N
# multiply-adds per grid element and the FFT arm about one pass, so the row's
# third entry bounds K/N.  Measured on A100 (``runs/runtime/
# f3_fft_adoption_20260925/sweep_support_fraction.out``: 2-D and 3-D, N 24–128,
# in and out supports), the GEMM wins 1.08–2.8× at every K/N ≤ 0.54 except 2-D
# out-support at small N.  The first loss above 0.54 is at N = 128, K/N = 0.55
# (out-support, 0.74–0.83×).  The bound 0.54 keeps Fe's 13/25 union box.
# The fourth entry is the supported-axis N range of a plan over one or two
# axes.  2-D out-supports lose at N 16–30 (0.60–0.97×; N = 27 wins 1.08–1.14×)
# and win from N = 32 (``sweep_small_n.out``).  3-D supports and 2-D
# in-supports win from N = 16/20 and keep the third entry's range.
# Missing entries mean no K/N bound and the same range.
# Kept 2026-09-25 (FP): at Fe 8³ in real-space GW, sphere↔box is 54–91% of the FFT
# time (estimate), and the supported-axis GEMM runs it at 0.50–0.73 of the FFT arm
# (claim 2764), cutting FFT time by 26–47%.  The empty full-axis column is kept for
# parts with weak FP64 (B300, sm_86/89/120), where a complex128 FFT is compute-bound
# and an emulated ZGEMM row is unmeasured.
# Two optional entries follow (absent: the A100 behaviour).  The fifth: whether an axis with
# only an OUTPUT support (a restriction) may take the GEMM (default True).  The sixth: whether
# the monolithic FFT arm runs on the device leg too (default False: a plan with no GEMM stage
# and no staged pruned 1-D FFT takes the XLA leg, as A100 measured).
#
# MI250X (one GCD), complex128, ``lorrax_fourier_plan_rocm`` against the XLA leg
# (pool log fplan_h2probe2, sweep at ~64 MB per box batch, K/N ~ 0.52): an input-support
# (embedding) axis on the rocBLAS ZGEMM is 0.38-0.88 of XLA's take + rocFFT at every 3-D N in
# 12..80 and 0.40-0.94 at every 2-D N in 16..128; a restriction GEMM is erratic (0.61-1.66,
# Fe's N = 25: 1.25), so restrictions stay on the FFT arm; and the device FFT arm (hipRTC remap +
# hipFFT) is 0.56-1.00 of XLA at every point (the reverse of A100), so it runs on the device
# leg.  Full axes stay FFT (unmeasured as GEMMs); the K/N bound is A100's (MI250X measured at
# 0.52 only).
GEMM_CROSSOVER: dict[str, tuple] = {
    # NVIDIA A100 / Hopper / Blackwell:
    # 3D supported-axis GEMM covers N in 16..64 (K/N <= 0.54): measured 1.16-2.22x faster
    # on A100 (Fe 25^3, Si 36^3, CrI3 56^2x189 via cuBLAS ZGEMM / cuBLASDx kPair);
    # larger 3D axes (N > 64) or higher K/N (> 0.54) route to staged pruned 1D cuFFT.
    # 1D/2D supports cap at N in 32..64 (matching _NVIDIA_FALLBACK & 3D range): Mode-1 untiled
    # cuBLASDx kPair wins at <=64 (1.18x at 64x64), whereas Mode-3 row-tiled 80x80/90x90 is
    # ~0.8x slower than 2D cuFFT + gather and incurs ~15s NVRTC cold compile.
    "NVIDIA A100": (range(0), range(16, 65), 0.54, range(32, 65)),
    "NVIDIA H100": (range(0), range(16, 65), 0.54, range(32, 65)),
    "NVIDIA H200": (range(0), range(16, 65), 0.54, range(32, 65)),
    "NVIDIA GH200": (range(0), range(16, 65), 0.54, range(32, 65)),
    "NVIDIA B200": (range(0), range(16, 65), 0.54, range(32, 65)),
    "AMD Instinct MI250X": (range(0), range(12, 81), 0.54, range(16, 129), False, True),
    "AMD Instinct MI300A": (range(0), range(12, 81), 0.54, range(16, 129), False, True),
    "AMD Instinct MI300X": (range(0), range(12, 81), 0.54, range(16, 129), False, True),
}

# Conservative fallbacks for future unrecognized NVIDIA / AMD data-center GPUs
# (weak-FP64 consumer/inference parts keep full FFT).
_NVIDIA_FALLBACK = (range(0), range(16, 65), 0.54, range(32, 65))
_AMD_FALLBACK = (range(0), range(12, 65), 0.54, range(16, 81), False, True)
_WEAK_FP64_TOKENS = ("GeForce", "RTX", "Quadro", "L4", "L40", "T4", "A10", "A16", "A40", "B300", "GB300")
_WEAK_FP64_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(t) for t in _WEAK_FP64_TOKENS) + r")(?![0-9])"
)

_NORMS = (None, "backward", "ortho", "forward")


def _crossover_row(device_kind: str) -> tuple:
    row = next((r for p, r in GEMM_CROSSOVER.items() if device_kind.startswith(p)), None)
    if row is not None:
        return row
    if device_kind.startswith("NVIDIA ") and not _WEAK_FP64_RE.search(device_kind):
        return _NVIDIA_FALLBACK
    if device_kind.startswith("AMD "):
        return _AMD_FALLBACK
    return ()


def _axis_scale(n: int, sign: int, norm: str | None) -> float:
    """``jnp.fft``'s per-axis scale for this direction (fftn: sign -1)."""
    if norm == "ortho":
        return 1.0 / np.sqrt(n)
    scaled = "forward" if sign < 0 else "backward"
    return 1.0 / n if (norm or "backward") == scaled else 1.0


def dft_matrix(n: int, out_idx, in_idx, *, sign: int, scale: float = 1.0,
               dtype=np.complex128) -> np.ndarray:
    """``A[j', j] = scale · exp(sign·2πi·(out_idx[j']·in_idx[j] mod n)/n)``.

    The phase index is reduced exactly in int64 and centred on ``(-n/2, n/2]``
    before the float64 exponential.
    """
    o = np.asarray(out_idx, dtype=np.int64) % n
    i = np.asarray(in_idx, dtype=np.int64) % n
    m = np.outer(o, i) % n
    m = np.where(2 * m > n, m - n, m)
    a = np.exp((sign * 2.0 * np.pi / n) * 1j * m.astype(np.float64))
    return (scale * a).astype(dtype)


def gemm_crossover(device_kind: str) -> tuple[range, range, float, range]:
    """``(full-axis N range, supported-axis N range, max supported n_in·n_out/N²,
    supported-axis N range of a 1- or 2-axis plan)`` taking the GEMM."""
    row = _crossover_row(device_kind) or (range(0), range(0))
    return (row[0], row[1], row[2] if len(row) > 2 else 1.0,
            row[3] if len(row) > 3 else row[1])


def native_policy(device_kind: str) -> tuple[bool, bool]:
    """``(restriction axes may take the GEMM, the FFT arm runs on the device leg)`` of the
    device's GEMM_CROSSOVER row (its optional fifth and sixth entries; ``(True, False)``)."""
    row = _crossover_row(device_kind)
    return (bool(row[4]) if len(row) > 4 else True, bool(row[5]) if len(row) > 5 else False)


def _default_leg():
    """``None``: the leg follows the platform the call is lowered for.  Tests and
    the sweep force ``'xla'`` or ``'ffi'`` by patching this."""
    return None


def _leg_present(leg: str, mesh) -> bool:
    """Whether the plan can be lowered for device leg ``leg``: the mesh's platform, else any
    device of the leg's JAX platform in this process."""
    if mesh is not None:
        from ffi.gate import mesh_ffi_platform
        return mesh_ffi_platform(mesh) == leg
    from lxkit import LEGS
    try:
        return len(jax.devices(LEGS[leg].jax_platforms[0])) > 0
    except RuntimeError:
        return False


def _process_leg() -> str:
    """The leg of this process's default devices, by vendor (``device.platform`` is ``'gpu'``
    for every GPU vendor): ``'CUDA'``, ``'ROCM'`` or ``'cpu'``."""
    from ffi.gate import device_vendor
    from lxkit import LEGS
    vendor = device_vendor(jax.devices()[0])
    return next((k for k, leg in LEGS.items() if leg.vendor == vendor), "cpu")


def _staged_fft_plan(
    d: int,
    f_slots: list[int],
    n_ext: list[int],
    cur_ext: list[int],
    kout_ext: list[int],
    is_gemm: list[bool],
    sup_in: list[bool],
    sup_out: list[bool],
) -> list[int] | None:
    """Mirror ``fourier_plan_common.h``'s transpose-aware staged-FFT cost search.

    Returns the winning physical-slot order when staged pruned 1-D FFTs beat a
    monolithic multi-D FFT (``staged_cost <= mono_cost``), else ``None``.
    """
    has_in = any(sup_in[i] and cur_ext[i] < n_ext[i] for i in f_slots)
    has_out = any(sup_out[i] and kout_ext[i] < n_ext[i] for i in f_slots)
    if len(f_slots) < 2 or not (has_in or has_out):
        return None
    # Small L2-resident pure-FFT output-only (box->sphere) boxes (<= 1 MiB/wfn) with moderate fill
    # (e.g. Si 32^3, 19^3/32^3 = 0.209) run faster as one monolithic multi-D FFT than
    # 3-stage 1D FFT + 3 transposes (0.589 ms vs 0.797 ms on A100).
    fft_full_vol = math.prod(n_ext[i] for i in f_slots)
    fft_out_vol = math.prod(kout_ext[i] for i in f_slots)
    if (not any(is_gemm) and not has_in and has_out
            and fft_full_vol <= 65536 and float(fft_out_vol) > 0.16 * float(fft_full_vol)):
        return None
    full_ext = [cur_ext[i] if is_gemm[i] else n_ext[i] for i in range(d)]
    fin_ext = [cur_ext[i] if is_gemm[i] else kout_ext[i] for i in range(d)]
    v_in = float(math.prod(cur_ext))
    v_full = float(math.prod(full_ext))
    v_out = float(math.prod(fin_ext))
    mono_cost = (
        (v_in + v_full if has_in else 0.0)
        + 2.0 * float(len(f_slots)) * v_full
        + (2.0 * v_out if has_out else 0.0)
    )
    best_cost = mono_cost
    best_seq: list[int] | None = None
    for seq in itertools.permutations(sorted(f_slots)):
        layout = list(range(d))
        ext = list(cur_ext)
        need_e = [not is_gemm[i] and sup_in[i] for i in range(d)]
        need_r = [not is_gemm[i] and sup_out[i] for i in range(d)]
        cost = 0.0

        def _emit_remap(next_layout: list[int], r_ax: int, e_ax: int) -> None:
            nonlocal cost, layout, ext
            perm_diff = any(next_layout[p] != layout[p] for p in range(d))
            do_r = r_ax >= 0 and need_r[r_ax]
            do_e = e_ax >= 0 and need_e[e_ax]
            if not perm_diff and not do_r and not do_e:
                return
            iv = float(math.prod(ext))
            next_ext = [1] * d
            for p in range(d):
                lax = next_layout[p]
                sp = layout.index(lax)
                if do_r and lax == r_ax:
                    next_ext[p] = kout_ext[lax]
                    need_r[lax] = False
                elif do_e and lax == e_ax:
                    next_ext[p] = n_ext[lax]
                    need_e[lax] = False
                else:
                    next_ext[p] = ext[sp]
            ov = float(math.prod(next_ext))
            cost += min(iv, ov) + ov
            layout = next_layout
            ext = next_ext

        prev_ax = -1
        for k, fax in enumerate(seq):
            if layout[d - 1] == fax:
                next_l = list(layout)
            elif d == 2:
                next_l = [layout[1], layout[0]]
            elif k + 1 == len(seq) and fax == 2:
                next_l = [0, 1, 2]
            elif layout[0] == fax:
                next_l = [layout[1], layout[2], layout[0]]
            elif is_gemm[layout[0]]:
                next_l = [layout[0], layout[2], layout[1]]
            else:
                next_l = [layout[2], layout[0], layout[1]]
            _emit_remap(next_l, prev_ax, fax)
            cost += 2.0 * float(math.prod(ext))
            prev_ax = fax
        _emit_remap(list(range(d)), prev_ax, -1)
        if any(need_e) or any(need_r):
            continue
        if cost <= mono_cost and (best_seq is None or cost < best_cost - 1e-6):
            best_cost = cost
            best_seq = list(seq)
    return best_seq


class LocalFourierPlan:
    """A jnp.fft-convention transform over ``axes`` with optional supports.

    ``extents`` are the full grid sizes ``N`` aligned with ``axes``;
    ``in_support``/``out_support`` map an axis (as written in ``axes``) to an
    integer index array.  ``plan(x)`` requires ``x.dtype == dtype`` and the
    compact extent on every in-support axis, the full extent elsewhere.
    ``out_perm`` returns ``jnp.transpose(y, out_perm)`` instead of ``y``.
    ``device_kind`` defaults to the kind of ``mesh``'s first device, else
    ``jax.devices()[0]``'s (it chooses GEMM axes only, never correctness).
    A plan with a GEMM stage, staged pruned 1-D FFT, or ``native_fft`` chooses
    its leg when the call is lowered, from the platform it is lowered for
    (``jax.lax.platform_dependent``): one custom call on a leg with a route row
    (``ffi.fft.FOURIER_PLAN_TARGETS``: ``lorrax_fourier_plan_mathdx`` on CUDA,
    ``lorrax_fourier_plan_rocm`` on ROCM), XLA ops elsewhere, so a CPU operand
    in a GPU process takes the XLA leg.  A pure monolithic FFT plan without
    ``native_fft`` takes the XLA leg everywhere (``plan.leg == 'xla'``, set at
    construction).  The fused pair's nvidia-mathdx wheel is checked at
    construction (``ffi.fft.pair_build_attrs``).  Contract on every platform:
    complex128, at most three transform axes (``GATE fourier-plan-contract`` otherwise).
    ``plan.stages`` lists ``(axis, 'gemm'|'fft', n_in, n_out)`` in execution
    order on both legs.  ``in_gather`` (with
    the caller's ``mesh``) is the cylinder-plane form of the module docstring;
    only it takes ``plan(x, start, size)``.
    """

    def __init__(self, extents, axes, *, sign: int, norm: str | None = "backward",
                 dtype=jnp.complex128,
                 in_support: Mapping[int, np.ndarray] | None = None,
                 out_support: Mapping[int, np.ndarray] | None = None,
                 out_perm: tuple[int, ...] | None = None,
                 in_gather: tuple | None = None, mesh=None,
                 device_kind: str | None = None):
        extents, axes = tuple(int(n) for n in extents), tuple(int(a) for a in axes)
        if len(extents) != len(axes) or len(set(axes)) != len(axes):
            raise ValueError(f"LocalFourierPlan: extents {extents} and axes {axes} "
                             "must align one-to-one with distinct axes")
        if sign not in (-1, 1):
            raise ValueError(f"LocalFourierPlan: sign must be -1 or +1, got {sign!r}")
        if norm not in _NORMS:
            raise ValueError(f"LocalFourierPlan: norm must be one of {_NORMS}, got {norm!r}")
        self.dtype = jnp.dtype(dtype)
        if self.dtype != jnp.complex128 or not 1 <= len(axes) <= 3:
            raise ValueError(
                f"GATE fourier-plan-contract: got dtype {self.dtype} over {len(axes)} axes; "
                "want complex128 over 1 to 3 transform axes; why: the CUDA leg "
                "(lorrax_fourier_plan_mathdx) serves exactly that, and the plan keeps one contract "
                "on every platform; fix: cast to complex128, or split the transform")
        in_support, out_support = dict(in_support or {}), dict(out_support or {})
        self._gather = None
        self._build = {}
        if in_gather is not None:
            if (axes != (-2, -1) or sign != -1 or (norm or "backward") != "backward"
                    or in_support or out_support or out_perm is not None or mesh is None):
                raise ValueError(
                    "LocalFourierPlan: in_gather is the forward 'backward'-norm plane "
                    "transform over axes (-2, -1) with no supports or out_perm, and "
                    f"needs the caller's mesh; got extents {extents}, axes {axes}, "
                    f"sign {sign}, norm {norm!r}, mesh {mesh!r}")
            from ffi.fft import make_plane_fft_gather
            plane_from_col, n_col = in_gather
            self._gather = make_plane_fft_gather(mesh, plane_from_col, int(n_col), extents)
            self.extents, self.axes, self.sign, self.norm = extents, axes, sign, norm
            self.stages = [(axes, "gather-fft", int(n_col), extents[0] * extents[1])]
            self.leg = None             # the factory chooses mathdx mode 10 or its XLA route
            return
        for name, sup in (("in_support", in_support), ("out_support", out_support)):
            if set(sup) - set(axes):
                raise ValueError(f"LocalFourierPlan: {name} keys {sorted(sup)} "
                                 f"are not all in axes {axes}")
        # A support listing the whole axis in order is no support: that axis
        # is full, and a full axis takes the full-axis row (A100: the FFT).
        n_of = dict(zip(axes, extents))
        for sup in (in_support, out_support):
            for ax in [a for a, idx in sup.items()
                       if np.array_equal(np.asarray(idx).ravel() % n_of[a], np.arange(n_of[a]))]:
                del sup[ax]
        if device_kind is None:
            device_kind = (mesh.devices.flat[0] if mesh is not None else jax.devices()[0]).device_kind
        self.device_kind = str(device_kind)
        n_full, n_sup, kn_max, n_sup12 = gemm_crossover(self.device_kind)
        restrict_gemm, native_fft = native_policy(self.device_kind)
        if len(axes) < 3:
            n_sup = n_sup12

        self.extents, self.axes, self.sign, self.norm = extents, axes, sign, norm
        gemm, fft, embed, take, self.stages = [], [], [], [], []
        self._axis = {}                 # ax -> (n, in_idx, out_idx, supported_in, supported_out)
        for n, ax in zip(extents, axes):
            i_idx = np.asarray(in_support.get(ax, np.arange(n)), dtype=np.int64).ravel() % n
            o_idx = np.asarray(out_support.get(ax, np.arange(n)), dtype=np.int64).ravel() % n
            if i_idx.size == 0 or o_idx.size == 0:
                raise ValueError(f"LocalFourierPlan: empty support on axis {ax}")
            if np.unique(i_idx).size != i_idx.size:
                raise ValueError(f"LocalFourierPlan: in_support on axis {ax} repeats an index")
            supported = ax in in_support or (restrict_gemm and ax in out_support)
            self._axis[ax] = (n, i_idx, o_idx, ax in in_support, ax in out_support)
            if (n in n_sup and i_idx.size * o_idx.size <= kn_max * n * n) if supported else n in n_full:
                A = dft_matrix(n, o_idx, i_idx, sign=sign,
                               scale=_axis_scale(n, sign, norm), dtype=self.dtype)
                gemm.append((o_idx.size / i_idx.size, ax, A))
                continue
            fft.append(ax)
            if ax in in_support:        # position of each full index in x; K → zero
                pos = np.full(n, i_idx.size, dtype=np.int32)
                pos[i_idx] = np.arange(i_idx.size, dtype=np.int32)
                embed.append(("embed", ax, pos))
            if ax in out_support:
                take.append(("take", ax, o_idx.astype(np.int32)))
            self.stages.append((ax, "fft", i_idx.size, o_idx.size))
        # Shrinking GEMMs first, then the FFT group (staged pruned 1D FFTs when
        # per-axis supports cut intermediate volume/HBM below a monolithic multi-D
        # FFT, else embed -> one multi-D transform -> restrict), expanding GEMMs last;
        # within a ratio the last-listed axis first.
        rank = {ax: -i for i, ax in enumerate(axes)}       # minor-most listed axis first
        order = sorted(range(len(gemm)), key=lambda s: (gemm[s][0], rank[gemm[s][1]]))
        pre = [("gemm", gemm[s][1], gemm[s][2]) for s in order if gemm[s][0] < 1]
        post = [("gemm", gemm[s][1], gemm[s][2]) for s in order if gemm[s][0] >= 1]
        self._staged_fft = False
        if len(fft) >= 2:
            d = len(axes)
            phys = sorted(axes) if (all(a < 0 for a in axes) or all(a >= 0 for a in axes)) else list(axes)
            gemm_set = {ax for _, ax, _ in pre} | {ax for _, ax, _ in post}
            pre_set = {ax for _, ax, _ in pre}
            n_ext = [self._axis[a][0] for a in phys]
            cur_ext = [self._axis[a][2].size if a in pre_set else self._axis[a][1].size for a in phys]
            kout_ext = [self._axis[a][2].size for a in phys]
            is_gemm = [a in gemm_set for a in phys]
            sup_in = [self._axis[a][3] for a in phys]
            sup_out = [self._axis[a][4] for a in phys]
            f_slots = [i for i, a in enumerate(phys) if a not in gemm_set]
            best_seq = _staged_fft_plan(d, f_slots, n_ext, cur_ext, kout_ext, is_gemm, sup_in, sup_out)
            if best_seq is not None:
                embed_by = {ax: pos for _, ax, pos in embed}
                take_by = {ax: oidx for _, ax, oidx in take}
                staged_ops = []
                for slot in best_seq:
                    a = phys[slot]
                    if self._axis[a][3]:
                        staged_ops.append(("embed", a, embed_by[a]))
                    staged_ops.append(("fft1d", a, None))
                    if self._axis[a][4]:
                        staged_ops.append(("take", a, take_by[a]))
                self._staged_fft = True
                mid = [("fft_staged", tuple(staged_ops), None)]
            else:
                mid = embed + [("fft", tuple(fft), None)] + take
        else:
            mid = embed + ([("fft", tuple(fft), None)] if fft else []) + take
        self._ops = pre + mid + post
        self.out_perm = None if out_perm is None else tuple(int(a) for a in out_perm)
        # Plans with a GEMM stage, staged pruned 1D FFT, or native_fft (ROCm) take the
        # device custom-call leg; pure full-box FFTs on CUDA stay on XLA (zero wrapper overhead).
        self.leg = None if (gemm or native_fft or self._staged_fft) else "xla"
        # Every device leg with a route row (ffi.fft.FOURIER_PLAN_TARGETS) is a branch of the
        # lowering-time choice; a present leg's handler must be loaded before lowering.
        # Only a leg present in this process (the mesh's, else any of its devices) is a branch:
        # the lowered program of a CUDA process is the one it was before the ROCM row existed.
        from ffi.fft import (
            FOURIER_PLAN_TARGETS,
            _require_target,
            fourier_plan_build_attrs,
            fourier_plan_supports_fused_pair,
        )
        self._n_gemm, self._build = len(gemm), {}
        for leg_key, target in FOURIER_PLAN_TARGETS.items():
            if _leg_present(leg_key, mesh):
                _require_target(target, leg_key)
                self._build[leg_key] = fourier_plan_build_attrs(leg_key, n_gemm=len(gemm))
                if len(gemm) >= 2 and fourier_plan_supports_fused_pair(leg_key, self._build[leg_key]):
                    self._prewarm_fourier_pair(mesh)
        fft_stages = self.stages
        self.stages = ([(ax, "gemm", A.shape[1], A.shape[0]) for _, ax, A in pre]
                       + fft_stages
                       + [(ax, "gemm", A.shape[1], A.shape[0]) for _, ax, A in post])
        self._in_extent = {ax: (np.asarray(in_support[ax]).size if ax in in_support else n)
                           for n, ax in zip(extents, axes)}

    def _prewarm_fourier_pair(self, mesh) -> None:
        """Prewarm the CUDA cuBLASDx fused trailing-pair cubin when a 2D schedule fuses (0, 1)."""
        d = len(self.axes)
        if d != 2 or not (all(a < 0 for a in self.axes) or all(a >= 0 for a in self.axes)):
            return
        phys = sorted(self.axes)
        pos = {ax: i for i, ax in enumerate(phys)}
        order = [pos[ax] if kind == "gemm" else -1
                 for kind, ax, _ in self._ops if kind in ("gemm", "fft", "fft_staged")]
        for i in range(len(order) - 1):
            a0, a1 = order[i], order[i + 1]
            if a0 >= 0 and a1 >= 0 and {a0, a1} == {d - 2, d - 1}:
                _, i1, o1, _, _ = self._axis[phys[d - 2]]
                _, i2, o2, _, _ = self._axis[phys[d - 1]]
                from ffi.fft import prewarm_fourier_pair
                prewarm_fourier_pair(mesh, o1.size, i1.size, o2.size, i2.size)
                return

    def __call__(self, x, start=None, size=None, *,
                 pre_kvecs=None, post_kvecs=None,
                 pre_phase_sign: int = 1, post_phase_sign: int = 1):
        if (self._gather is not None or self._build) and not isinstance(x, jax.core.Tracer):
            from ffi.fft import wait_prewarm_ready
            wait_prewarm_ready()
        if self._gather is not None:
            if pre_kvecs is not None or post_kvecs is not None:
                raise ValueError("LocalFourierPlan: Bloch phase is not supported on in_gather plans")
            return self._gather(x) if start is None else self._gather(x, start, size)
        if start is not None:
            raise ValueError("LocalFourierPlan: the slab form (start, size) is in_gather only")
        if x.dtype != self.dtype:
            raise TypeError(f"LocalFourierPlan: x.dtype {x.dtype} != plan dtype {self.dtype}")
        for ax, k in self._in_extent.items():
            if x.shape[ax] != k:
                raise ValueError(f"LocalFourierPlan: axis {ax} of x has extent "
                                 f"{x.shape[ax]}, the plan expects {k}")
        if pre_phase_sign not in (-1, 1) or post_phase_sign not in (-1, 1):
            raise ValueError("LocalFourierPlan: pre_phase_sign and post_phase_sign must be -1 or +1")
        if pre_kvecs is not None:
            pre_kvecs = jnp.asarray(pre_kvecs, dtype=jnp.float64)
            if pre_kvecs.ndim != 2 or pre_kvecs.shape[1] != len(self.axes):
                raise ValueError(f"LocalFourierPlan: pre_kvecs shape {pre_kvecs.shape} != (n_k, {len(self.axes)})")
        if post_kvecs is not None:
            post_kvecs = jnp.asarray(post_kvecs, dtype=jnp.float64)
            if post_kvecs.ndim != 2 or post_kvecs.shape[1] != len(self.axes):
                raise ValueError(f"LocalFourierPlan: post_kvecs shape {post_kvecs.shape} != (n_k, {len(self.axes)})")
        has_phase = pre_kvecs is not None or post_kvecs is not None
        leg = _default_leg() or (None if (has_phase and self._build) else self.leg)
        if leg is not None:
            if leg == "ffi":
                return self._call_ffi(x, _process_leg(), pre_kvecs=pre_kvecs, post_kvecs=post_kvecs,
                                      pre_phase_sign=pre_phase_sign, post_phase_sign=post_phase_sign)
            return self._call_xla(x, pre_kvecs=pre_kvecs, post_kvecs=post_kvecs,
                                  pre_phase_sign=pre_phase_sign, post_phase_sign=post_phase_sign)
        from lxkit import LEGS
        if not has_phase:
            branches = {LEGS[k].jax_platforms[0]: (lambda x, k=k: self._call_ffi(x, k)) for k in self._build}
            return jax.lax.platform_dependent(x, default=self._call_xla, **branches)
        operands = (x, pre_kvecs, post_kvecs)
        default_fn = lambda op: self._call_xla(op[0], pre_kvecs=op[1], post_kvecs=op[2],
                                               pre_phase_sign=pre_phase_sign, post_phase_sign=post_phase_sign)
        branches = {
            LEGS[k].jax_platforms[0]: (
                lambda op, k=k: self._call_ffi(op[0], k, pre_kvecs=op[1], post_kvecs=op[2],
                                               pre_phase_sign=pre_phase_sign, post_phase_sign=post_phase_sign)
            )
            for k in self._build
        }
        return jax.lax.platform_dependent(operands, default=default_fn, **branches)

    def _apply_separable_phase(self, x, kvecs, *, phase_sign: int, is_output: bool):
        """Multiply ``x`` by ``exp(phase_sign·2πi Σ_a kvecs[:, a] · idx_a / N_a)`` along ``self.axes``."""
        nd = x.ndim
        d = len(self.axes)
        phys = sorted(a % nd for a in self.axes)
        trailing = list(range(nd - d, nd))
        moved = phys != trailing
        y = jnp.moveaxis(x, phys, trailing) if moved else x
        lead_shape = y.shape[:-d]
        trail_shape = y.shape[-d:]
        batch = int(np.prod(lead_shape)) if lead_shape else 1
        nk = int(kvecs.shape[0])
        if nk == 0 or batch == 0:
            return x
        if batch % nk != 0:
            raise ValueError(f"LocalFourierPlan: batch size {batch} is not divisible by kvecs rows {nk}")
        by_pos = {a % nd: a for a in self.axes}
        col_perm = [self.axes.index(by_pos[p]) for p in phys]
        y_flat = y.reshape((nk, batch // nk) + trail_shape)
        scale = jnp.complex128(int(phase_sign) * 2j * np.pi)
        for i, p in enumerate(phys):
            ax = by_pos[p]
            n, in_idx, out_idx, _, _ = self._axis[ax]
            coord = out_idx if is_output else in_idx
            frac = jnp.asarray(coord, dtype=jnp.float64) / float(n)
            kv = kvecs[:, col_perm[i]:col_perm[i] + 1]
            ph = jnp.exp(scale * kv * frac[None, :])
            bshape = [nk, 1] + [1] * d
            bshape[2 + i] = int(trail_shape[i])
            y_flat = y_flat * ph.reshape(bshape)
        y = y_flat.reshape(lead_shape + trail_shape)
        return jnp.moveaxis(y, trailing, phys) if moved else y

    def _call_xla(self, x, *, pre_kvecs=None, post_kvecs=None,
                  pre_phase_sign: int = 1, post_phase_sign: int = 1):
        """The XLA leg: each GEMM contracts its axis in place (``tensordot``, the new
        axis moved back to that position), the FFT group is one ``jnp.fft`` call.

        A transpose-minimising route search over GEMM orders and output placements
        (1.13-1.40x on this leg's GEMM chains, claim 2745) was removed 2026-09-25:
        <4% of FFT time on every NVIDIA platform we target.  Every CUDA build carries
        the complete NVIDIA stack (owner 2026-09-25), so on NVIDIA this leg runs a
        GEMM axis only when a caller forces it, which production never does, and
        cpu has no GEMM row.
        """
        if pre_kvecs is not None:
            x = self._apply_separable_phase(x, pre_kvecs, phase_sign=pre_phase_sign, is_output=False)
        nd = x.ndim
        fft = local_fftn3 if self.sign < 0 else local_ifftn3
        for kind, ax, A in self._ops:
            if kind == "fft":
                x = fft(x, axes=tuple(a % nd for a in ax), norm=self.norm)
                continue
            if kind == "fft_staged":
                for sub_kind, sub_ax, sub_A in ax:
                    p = sub_ax % nd
                    if sub_kind == "embed":
                        x = jnp.take(x, jnp.asarray(sub_A), axis=p, mode="fill", fill_value=0)
                    elif sub_kind == "fft1d":
                        x = fft(x, axes=(p,), norm=self.norm)
                    else:
                        x = jnp.take(x, jnp.asarray(sub_A), axis=p)
                continue
            p = ax % nd
            if kind == "embed":         # one gather; out-of-range K reads zero
                x = jnp.take(x, jnp.asarray(A), axis=p, mode="fill", fill_value=0)
            elif kind == "take":
                x = jnp.take(x, jnp.asarray(A), axis=p)
            else:                       # A (N', K) against axis p (K)
                x = jnp.moveaxis(jnp.tensordot(x, jnp.asarray(A), axes=((p,), (1,))), -1, p)
        if post_kvecs is not None:
            x = self._apply_separable_phase(x, post_kvecs, phase_sign=post_phase_sign, is_output=True)
        if self.out_perm is not None:
            x = jnp.transpose(x, [a % nd for a in self.out_perm])
        return x

    def _trailing_transpose_plan(self, cols):
        """Cached transpose plan on trailing axes (swapped supports, same sign and scale)."""
        cache = getattr(self, "_transpose_cache", None)
        if cache is None:
            cache = {}
            self._transpose_cache = cache
        key = tuple(
            (int(c[0]), bool(c[3]), bool(c[4]),
             c[1].tobytes() if c[3] else b"",
             c[2].tobytes() if c[4] else b"")
            for c in cols
        )
        tp = cache.get(key)
        if tp is None:
            if any(c[4] and np.unique(c[2]).size != c[2].size for c in cols):
                return None
            d = len(cols)
            t_axes = tuple(range(-d, 0))
            t_extents = tuple(int(c[0]) for c in cols)
            t_in = {ax: c[2] for ax, c in zip(t_axes, cols) if c[4]}
            t_out = {ax: c[1] for ax, c in zip(t_axes, cols) if c[3]}
            tp = LocalFourierPlan(
                t_extents, t_axes, sign=self.sign, norm=self.norm,
                dtype=self.dtype, in_support=t_in, out_support=t_out,
                device_kind=self.device_kind,
            )
            cache[key] = tp
        return tp

    def _call_ffi(self, x, leg, *, pre_kvecs=None, post_kvecs=None,
                  pre_phase_sign: int = 1, post_phase_sign: int = 1):
        """A device leg (``leg``, a key of ``ffi.fft.FOURIER_PLAN_TARGETS``): the transform
        axes are moved trailing (free when they already are), then one custom call executes
        the same stages row-major (GEMMs by the vendor BLAS with the matrix broadcast, the FFT
        group by the vendor FFT; on CUDA the two trailing axes' GEMMs, back to back, as one
        cuBLASDx plane kernel when a block fits it on the device)."""
        from ffi.fft import (
            fourier_plan_build_attrs,
            fourier_plan_ffi,
            fourier_plan_pre_phase_before_gemm,
        )
        nd = x.ndim
        phys = sorted(a % nd for a in self.axes)
        trailing = list(range(nd - len(phys), nd))
        by_pos = {a % nd: a for a in self.axes}
        pos = {by_pos[p]: i for i, p in enumerate(phys)}      # plan axis -> trailing slot
        cols = [self._axis[by_pos[p]] for p in phys]
        gemm_axes = {ax for kind, ax, _ in self._ops if kind == "gemm"}
        order = []
        for kind, ax, _ in self._ops:
            if kind == "gemm":
                order.append(pos[ax])
            elif kind in ("fft", "fft_staged"):
                order.append(-1)
        if fourier_plan_pre_phase_before_gemm(leg) and pre_kvecs is not None and order and order[0] >= 0:
            x = self._apply_separable_phase(x, pre_kvecs, phase_sign=pre_phase_sign, is_output=False)
            pre_kvecs = None
        if phys != trailing:
            x = jnp.moveaxis(x, phys, trailing)
        col_perm = [self.axes.index(by_pos[p]) for p in phys]
        def _orient_kvecs(kv, sgn):
            if kv is None:
                return None
            if col_perm != list(range(len(phys))):
                kv = kv[:, jnp.asarray(col_perm, dtype=jnp.int32)]
            return kv if sgn == 1 else (-kv)
        pre_arg = _orient_kvecs(pre_kvecs, pre_phase_sign)
        post_arg = _orient_kvecs(post_kvecs, post_phase_sign)
        ffi_kw = dict(
            n=[c[0] for c in cols], kin=[c[1].size for c in cols],
            kout=[c[2].size for c in cols], in_idx=np.concatenate([c[1] for c in cols]),
            out_idx=np.concatenate([c[2] for c in cols]), sup_in=[int(c[3]) for c in cols],
            sup_out=[int(c[4]) for c in cols],
            gemm=[int(by_pos[p] in gemm_axes) for p in phys],
            scale=[_axis_scale(c[0], self.sign, self.norm) for c in cols], order=order,
            sign=self.sign, leg=leg,
            **(self._build[leg] if leg in self._build else
               fourier_plan_build_attrs(leg, n_gemm=self._n_gemm)),
        )
        if pre_arg is None and post_arg is None:
            def _fwd(_, z):
                return fourier_plan_ffi(z, **ffi_kw)

            def _trans(_, ct):
                t_plan = self._trailing_transpose_plan(cols)
                if t_plan is not None:
                    return (t_plan._call_ffi(ct, leg) if (t_plan.leg != "xla" and leg in t_plan._build)
                            else t_plan._call_xla(ct))
                out = ct
                for i, c in enumerate(cols):
                    ax = i - len(cols)
                    A = dft_matrix(c[0], c[2], c[1], sign=self.sign,
                                   scale=_axis_scale(c[0], self.sign, self.norm), dtype=self.dtype)
                    out = jnp.moveaxis(jnp.tensordot(out, jnp.asarray(A), axes=((ax,), (0,))), -1, ax)
                return out

            y = jax.custom_derivatives.linear_call(_fwd, _trans, (), x)
        else:
            y = fourier_plan_ffi(x, pre_kvecs=pre_arg, post_kvecs=post_arg, **ffi_kw)
        if phys != trailing:
            y = jnp.moveaxis(y, trailing, phys)
        if self.out_perm is not None:
            y = jnp.transpose(y, [a % nd for a in self.out_perm])
        return y
