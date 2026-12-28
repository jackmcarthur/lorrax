"""Contract static screened exchange and Coulomb hole on canonical parent wavefunctions."""
from __future__ import annotations

from ffi import _services
_services.ensure_on_path()
from distrib_la import mesh_key as _mesh_key
import contextlib
import dataclasses
from functools import lru_cache, partial
import gc
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .greens_function_kernel import build_G
from .wavefunction_bundle import project as _project
from .wavefunction_bundle import (SIGMA_CONV_G7D_SPEC, V_FFT5D_SPEC,
                                  sigma_conv_operand)

#: Compiled executables for the 1-q host-spill static COHSEX path (keyed only by
#: ``(prog, static arg shapes/dtypes/shardings)`` — zero device arrays stored).
_STATIC_1Q_COMPILED: dict = {}


def _compile_arg_sig(args):
    """Static pytree signature (shapes/dtypes/shardings) for executable cache keys."""
    return (
        jax.tree.structure(args),
        tuple(
            (tuple(x.shape), str(x.dtype), getattr(x, "format", getattr(x, "sharding", None)))
            if hasattr(x, "shape") and hasattr(x, "dtype")
            else (type(x), x)
            for x in jax.tree.leaves(args)
        ),
    )


# ---------------------------------------------------------------------------
# Gij — occupation projector in band space.  Static COHSEX uses the
# band-space occupation projector (not the τ-phase form used by chi0);
# kept alongside the COHSEX kernels because it's only consumed here.
# ---------------------------------------------------------------------------

def _spin_capacity(meta) -> float:
    """Electrons per occupied band, from meta's DECLARED spin structure.

    Delegates to the ONE canonical helper
    (``psp.get_DFT_mtxels.spin_degeneracy_factor`` — ``Meta`` duck-types
    the two attrs it reads, and bispinor meta.nspinor=4 yields exactly
    1.0, like nspinor=2).  The presence check exists because the helper
    getattr-defaults a missing attr to 1, which would hand a meta that
    never declared its spin structure the SCALAR factor 2 *silently* —
    the V_H it scales is a ~500 eV quantity, so refuse loudly instead.
    """
    for attr in ("nspin", "nspinor"):
        if not hasattr(meta, attr):
            raise AttributeError(
                f"cohsex_sigma: meta.{attr} is missing — the Hartree ρ and "
                f"the fixed-N window check are capacity-weighted (2 e⁻ per "
                f"band iff nspin == nspinor == 1), so meta must declare its "
                f"spin structure (got a {type(meta).__name__} without it).  "
                f"Fix: pass a common.meta.Meta, or give the stub explicit "
                f"nspin/nspinor.")
    # Computed from meta's own declared file-spin structure.  NOT delegated
    # to psp.get_DFT_mtxels.spin_degeneracy_factor: that helper is now the
    # loader's occupation-capacity entry point (wfn.occupation_state_capacity) and
    # takes a WfnLoader, not a Meta.  nspinor_wfnfile keeps bispinor
    # (meta.nspinor=4, file 2) at exactly 1.0.
    return 2.0 if (int(meta.nspin) == 1
                   and int(getattr(meta, "nspinor_wfnfile", meta.nspinor))
                   == 1) else 1.0


def _occ_weights_1d(meta, occupation_state=None) -> np.ndarray:
    """Host ``(nk, nb_sigma)`` float64 occupation vector with full electron-count validation."""
    if occupation_state is not None:
        f = np.asarray(occupation_state.f_kn)
        if np.iscomplexobj(f):
            raise TypeError("build_Gij requires real occupation weights")
        f = f.astype(np.float64).reshape(int(meta.nk_tot), -1)
        if f.shape[1] < int(meta.nb_sigma):
            raise ValueError(
                f"build_Gij: occupation state carries {f.shape[1]} bands but "
                f"the sigma window needs {int(meta.nb_sigma)}.")
        f_win = f[:, : int(meta.nb_sigma)]
        n_win = (_spin_capacity(meta)
                 * float(np.sum(f_win)) / float(meta.nk_tot))
        n_target = float(occupation_state.n_electrons)
        if abs(n_win - n_target) > 1.0e-8:
            raise ValueError(
                f"build_Gij: the sigma window holds {n_win:.10f} electrons "
                f"but the occupation state solved for {n_target:.10f}.  The "
                "Hartree density would be missing weight carried by bands "
                "outside the window; widen nb_sigma or re-solve.")
        return np.ascontiguousarray(f_win, dtype=np.float64)
    if int(meta.nb_sigma) < int(meta.nelec):
        raise ValueError(
            f"build_Gij: sigma window has {int(meta.nb_sigma)} bands but the "
            f"system has {int(meta.nelec)} occupied bands.  The Hartree "
            f"density would be missing {int(meta.nelec) - int(meta.nb_sigma)} "
            "occupied bands, which no centroid count can repair.")
    nocc = min(int(meta.nelec), int(meta.nb_sigma))
    occ = np.zeros((int(meta.nk_tot), int(meta.nb_sigma)), dtype=np.float64)
    occ[:, :nocc] = 1.0
    return occ


def _build_occ_kn(meta, mesh_xy: Mesh, occupation_state=None) -> jax.Array:
    """Compact ``(nk, nb_sigma)`` occupation weights on device (avoids ``O(nb_sigma^2)`` Gij)."""
    from common.collectives import device_put_process_local
    return device_put_process_local(
        _occ_weights_1d(meta, occupation_state),
        NamedSharding(mesh_xy, P(None, None)))


def build_Gij(meta, mesh_xy: Mesh, occupation_state=None) -> jax.Array:
    """Occupation projector G_ij = diag(1,...,1,0,...,0) for sigma bands.

    **Band coverage — the Hartree density is complete regardless of
    ``nval``.**  The Σ slice this multiplies is
    ``BandSlices.sigma = slice(0, b3 - b0)``, i.e. global bands
    ``[b0, b3) = [0, nelec + ncond)``, so the ``nocc = min(nelec,
    nb_sigma) = nelec`` rows set to 1 below are global bands
    ``[0, nelec)`` — *every* occupied band, including deep semicore, for
    any ``nval``.  (A second, unused ``Meta.band_ranges.sigma = (b1, b3)``
    convention used to exist and suggested — falsely — that a deck with
    ``nval < nelec`` drops occupied bands out of ρ.  It is deleted;
    ``BandSlices`` is the only band-window source.)

    ─ NOTE TO FUTURE EDITORS — THE numpy USAGE BELOW IS INTENTIONAL ─
    The all-``jnp`` version fired 8 standalone pjits per call for zero runtime
    benefit.  Internal static Σ paths use :func:`_build_occ_kn` ``(nk, nb_sigma)``
    so no dense ``(nk, nb_sigma, nb_sigma)`` matrix is replicated unless an
    explicit 3-D ``Gij`` is requested.
    """
    occ = _occ_weights_1d(meta, occupation_state)
    Gij = np.zeros((int(meta.nk_tot), int(meta.nb_sigma), int(meta.nb_sigma)),
                   dtype=np.float64)
    idx = np.arange(int(meta.nb_sigma))
    Gij[:, idx, idx] = occ
    from common.collectives import device_put_process_local
    return device_put_process_local(
        Gij, NamedSharding(mesh_xy, P(None, None, None)))


def _resolve_Gij(Gij, meta, mesh_xy: Mesh, occupation_state, *, compact: bool = False,
                 host: bool = False):
    """The ONE place the static Σ entries decide their occupation projector.

    ``Gij`` supplied by the caller still wins — the SC-COHSEX loop iterates
    on its own projector.  With ``compact=True`` and ``Gij is None``, returns
    the 2-D ``(nk, nb_sigma)`` weight vector instead of materialising an
    ``O(nk * nb_sigma^2)`` replicated diagonal matrix.  With ``host=True`` and
    ``Gij is None``, keeps the compact vector as a host NumPy array so parent
    row selection and padding run without an extra device roundtrip/compile.
    """
    if Gij is None:
        if host:
            return _occ_weights_1d(meta, occupation_state)
        return (_build_occ_kn(meta, mesh_xy, occupation_state) if compact
                else build_Gij(meta, mesh_xy, occupation_state))
    if occupation_state is not None:
        raise ValueError(
            "static Sigma: both an explicit Gij and an occupation_state "
            "were supplied.  The explicit projector would silently ignore "
            "the state's diag(f) weights; pass one or the other.")
    return Gij


# ---------------------------------------------------------------------------
# Kernel factory — one cached build produces all three static kernels
# (sigma_sx, sigma_coh, hartree) for a given (mesh, kgrid).  Chi0 and
# PPM sigma use the same factory pattern.
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(1, 2))
def _occ_diag_full(Gij, nb_sigma, nb_full):
    """``(nk, nb)`` weights or ``(nk, nb, nb)`` diagonal matrix
    -> ``(nk, nb_full)`` weight vector zero-padded beyond ``nb``."""
    if nb_sigma > nb_full:
        raise ValueError(
            f"_occ_diag_full: nb_sigma={nb_sigma} exceeds nb_full={nb_full}")
    diag = Gij if Gij.ndim == 2 else jnp.diagonal(Gij, axis1=1, axis2=2)
    if diag.shape[1] > nb_full:
        raise ValueError(
            f"_occ_diag_full: diagonal band count {diag.shape[1]} "
            f"exceeds nb_full={nb_full}")
    return jnp.pad(diag, ((0, 0), (0, nb_full - diag.shape[1])))


def _occ_diag_host_pad(Gij, nb_sigma: int, nb_full: int) -> np.ndarray:
    """Host diagonal extraction + zero-padding to ``nb_full`` (refusing oversized ``Gij``)."""
    if nb_sigma > nb_full:
        raise ValueError(
            f"_occ_diag_full: nb_sigma={nb_sigma} exceeds nb_full={nb_full}")
    g_np = np.asarray(jax.device_get(Gij) if isinstance(Gij, jax.Array) else Gij)
    diag = g_np if g_np.ndim == 2 else np.diagonal(g_np, axis1=1, axis2=2)
    if diag.shape[1] > nb_full:
        raise ValueError(
            f"_occupied_weights_host: diagonal band count {diag.shape[1]} "
            f"exceeds nb_full={nb_full}")
    # Weights of the Sigma window, or of every stored band (gw.band_tail_electrons).
    return np.pad(diag, ((0, 0), (0, nb_full - diag.shape[1])))


def _face_kwargs(wfns) -> dict:
    """Select the canonical Sigma face shapes, typed parent transport and output window."""
    from .wavefunction_bundle import sigma_face_kernel_kwargs
    return {**sigma_face_kernel_kwargs(wfns), "nb_window": int(wfns.slices.nb_sigma)}


_cohsex_kernel_cache: dict[tuple[object, ...], tuple] = {}
_static_convolution_cache: dict[tuple[object, ...], object] = {}


class StaticConvolution(NamedTuple):
    """The static Σ convolution: ``fn(G_k, V, prefactor)``, or ``prep(V)`` once and
    ``apply(G_k, prepared, prefactor)`` per Green (the full-k face route; the parent
    route runs the Σ τ node kernel, ``ppm_tau_kernel._sigma_subtile_kernel``).  ``V`` is a
    ``symmetry_maps.QirrOperator``: its wedge is unfolded on the load of its
    k-transform (``make_kfft_klead_unfold``), never stored at the full zone."""
    prep: object
    apply: object
    warm: object = None

    def __call__(self, G_k, interaction, prefactor):
        return self.apply(G_k, self.prep(interaction), prefactor)

    def warmed(self, interaction):
        """``interaction`` as an operator whose wedge kconv call is built and whose load
        tables are on the devices: call OUTSIDE a jit, so the consumer's jit
        takes the tables as arguments rather than as embedded constants."""
        op = interaction_operator(interaction)
        if self.warm is not None:
            op = self.warm(op)
        return op


@lru_cache(maxsize=2)
def _subtract_interaction_program(consume: bool):
    """``W - V``, donating ``W`` in place when owned."""
    def _sub(w, v):
        return w - v
    return jax.jit(_sub, donate_argnums=(0,) if consume else ())


def _is_host_interaction(interaction) -> bool:
    """True when ``interaction`` (or its ``QirrOperator.values``) is host/disk-staged."""
    if interaction is None:
        return False
    from common.collectives import is_host_spill
    from .v_source import is_v_source
    val = interaction.values if hasattr(interaction, "values") else interaction
    if is_v_source(val):
        return (not val.is_resident) or (val._row_indices is not None)
    return is_host_spill(val) or hasattr(val, "read_subtile_3d")


@lru_cache(maxsize=16)
def _mask_w_load_1q_program(mesh_xy: Mesh):
    """Mask ``w_load`` so only full-BZ rows belonging to wedge row ``iq`` are live (reads row 0)."""
    @jax.jit
    def _mask(row_a, lsrc_a, iq_):
        def _cut(r, l, q):
            keep = (r == q)[:, None]
            return jnp.zeros_like(r), jnp.where(keep, l, jnp.int32(-1))
        return jax.shard_map(
            _cut, mesh=mesh_xy,
            in_specs=(P(), P(None, "x"), P()),
            out_specs=(P(), P(None, "x")),
            check_vma=False,
        )(row_a, lsrc_a, iq_)
    return _mask


@lru_cache(maxsize=16)
def _pad_proj_faces_program(mesh_xy: Mesh, window, in_layout: str, single_face: bool = False):
    """Prepare ``(proj_xr_src, proj_yn_src)`` cut to ``window`` for explicit sub-tile gathers."""
    from runtime.padding import pad_to_axis

    if single_face:
        xr_spec = P(None, None, None, "y") if in_layout == "axis" else P(None, "x", None, "y")
        yn_spec = P(None, None, "y", None) if in_layout == "axis" else P(None, None, "y", "x")
        out_sh = (NamedSharding(mesh_xy, xr_spec), NamedSharding(mesh_xy, yn_spec))

        @partial(jax.jit, out_shardings=out_sh)
        def _prep_1x(psi_nmu):
            xr = psi_nmu if window is None else pad_to_axis(psi_nmu, window, axis=1)
            yn = xr.transpose(0, 2, 3, 1)
            return xr, yn

        return _prep_1x

    xr_spec = P(None, None, None, "x") if in_layout == "axis" else P(None, "y", None, "x")
    yn_spec = P(None, None, "y", None) if in_layout == "axis" else P(None, None, "y", "x")
    out_sh = (NamedSharding(mesh_xy, xr_spec), NamedSharding(mesh_xy, yn_spec))

    @partial(jax.jit, out_shardings=out_sh)
    def _prep(psi_mun, psi_nmu):
        xr = (psi_mun if window is None else pad_to_axis(psi_mun, window, axis=3)).transpose(0, 3, 1, 2)
        yn = (psi_nmu if window is None else pad_to_axis(psi_nmu, window, axis=1)).transpose(0, 2, 3, 1)
        return xr, yn

    return _prep


class _DiffStaticSource:
    """On-the-fly ``W - V`` sub-tile / 1-q reader (never materializes full ``(Q, mu, mu)``)."""

    def __init__(self, w_src, v_src):
        self.w_src = w_src
        self.v_src = v_src
        self.shape = tuple(int(s) for s in w_src.shape)
        self.dtype = np.dtype(np.complex128)
        self.active_q_indices = None

    def read_subtile_3d(self, rs: int, S_mu: int, cs: int, S_nu: int, sharding_3d) -> jax.Array:
        w_t = v_t = None
        try:
            w_t = self.w_src.read_subtile_3d(rs, S_mu, cs, S_nu, sharding_3d)
            v_t = self.v_src.read_subtile_3d(rs, S_mu, cs, S_nu, sharding_3d)
            return _subtract_interaction_program(True)(w_t, v_t)
        finally:
            if isinstance(v_t, jax.Array) and not v_t.is_deleted():
                v_t.delete()

    def read_1q_3d(self, q: int, sharding_3d) -> jax.Array:
        w_t = v_t = None
        try:
            w_t = self.w_src.read_1q_3d(q, sharding_3d)
            v_t = self.v_src.read_1q_3d(q, sharding_3d)
            return _subtract_interaction_program(True)(w_t, v_t)
        finally:
            if isinstance(v_t, jax.Array) and not v_t.is_deleted():
                v_t.delete()


def _as_static_subtile_source(val, mesh_xy: Mesh):
    """Wrap any 3D operator backing store as a sub-tile / 1-q reader via :class:`VSource`."""
    if hasattr(val, "read_subtile_3d"):
        return val
    from .v_source import VSource
    return VSource.of(val, mesh_xy=mesh_xy)


def _restrict_host_operator(V, W):
    """Restrict whole-zone host-backed ``V`` onto ``W.full_rows`` without GPU materialization."""
    if V.same_wedge(W):
        return V
    if not V.is_whole_zone():
        raise ValueError("screened_minus_bare: only a whole-zone operator restricts onto another wedge")
    from common.collectives import is_host_spill, view_q_spill_rows
    rows = [int(r) for r in np.asarray(W.full_rows, dtype=np.int64).reshape(-1)]
    if is_host_spill(V.values):
        return dataclasses.replace(W, values=view_q_spill_rows(V.values, rows))
    if hasattr(V.values, "select_rows"):
        return dataclasses.replace(W, values=V.values.select_rows(rows))
    return V.restrict(W)


def screened_minus_bare(W_q, V_q, *, consume_w: bool = False, mesh_xy: Mesh | None = None):
    """``W - V`` on W's wedge: V (a full-zone array or an operator on the same
    wedge) is read at the wedge rows, where its unfold is the identity.

    ``consume_w=True`` donates ``W_q``'s buffer in place when it does not alias
    ``V_q``; callers must not read ``W_q`` afterward (``V_q`` stays borrowed).
    When either ``W_q`` or ``V_q`` is host-staged (``QHostSpill`` / virtual reader),
    returns a lazy sub-tile difference source without materializing full ``(Q, mu, mu)``.
    """
    W = interaction_operator(W_q)
    if _is_host_interaction(W_q) or _is_host_interaction(V_q):
        V_op = _restrict_host_operator(interaction_operator(V_q), W)
        mesh = mesh_xy
        if mesh is None:
            for obj in (W.values, V_op.values):
                mesh = getattr(obj, "mesh_xy", None) or getattr(getattr(obj, "sharding", None), "mesh", None)
                if mesh is not None:
                    break
        if mesh is None:
            raise ValueError("screened_minus_bare: host-staged interaction requires mesh_xy")
        return W.with_values(_DiffStaticSource(
            _as_static_subtile_source(W.values, mesh),
            _as_static_subtile_source(V_op.values, mesh),
        ))
    V = interaction_operator(V_q).restrict(W)
    donate = bool(consume_w) and (W.values is not V.values)
    return W.with_values(_subtract_interaction_program(donate)(W.values, V.values))


def _hole_interaction(W_q, V_q, *, consume_w: bool = False, mesh_xy: Mesh | None = None):
    """The Coulomb hole's interaction: ``W - V``, or ``W`` itself when ``V_q`` is None
    (GN-PPM's invalid-pole static limit, whose ``W^c(0)`` is already ``W - V``)."""
    return W_q if V_q is None else screened_minus_bare(W_q, V_q, consume_w=consume_w, mesh_xy=mesh_xy)


def interaction_operator(interaction):
    """``interaction`` as a ``QirrOperator``: a full-zone array is its own trivial wedge."""
    from symmetry_maps import QirrOperator
    from .v_source import is_v_source
    if is_v_source(interaction) and interaction.is_resident and interaction._row_indices is None:
        interaction = interaction.source
    op = QirrOperator.of(interaction)
    if is_v_source(op.values) and op.values.is_resident and op.values._row_indices is None:
        op = op.with_values(op.values.source)
    return op


_wedge_prep_cache: dict[tuple[object, ...], object] = {}


def wedge_kconv(mesh_xy: Mesh, kgrid, op, *, norm="ortho"):
    """The mode-9 kconv call for ``op``'s wedge, built once per (mesh, grid, tables)."""
    from ffi import ffi_dial_key
    from common.fft_helpers import make_kfft_klead_unfold
    key = (_mesh_key(mesh_xy), tuple(int(v) for v in kgrid), ffi_dial_key(), norm,
           op.wedge_key())
    kconv = _wedge_prep_cache.get(key)
    if kconv is None:
        kconv = _wedge_prep_cache[key] = make_kfft_klead_unfold(
            mesh_xy, kgrid, op.load_tables(mesh_xy), norm=norm)
    return kconv


def wedge_prep(mesh_xy: Mesh, kgrid, op, *, norm="ortho"):
    """``make_kconv_klead``'s prep of ``op``'s full-zone interaction, read from its wedge
    (inside a consumer's jit: the kconv call is normally built already, see ``warmed``)."""
    return wedge_kconv(mesh_xy, kgrid, op, norm=norm)(op.values, None, op.load)


def _make_static_convolution(mesh_xy: Mesh, kgrid: tuple[int, int, int],
                             nk_tot: int, *, q0_only=False):
    """Own the normalized flat-k convolution of the scalar static sums.

    Every branch takes the Green in its own centroid-major order and puts it
    into the fused handler's operand order first (``sigma_conv_operand``), so
    Σ_k leaves every branch in the face projector's ``(nk, s, mu, s', nu)``.
    The four-current sums run on the sector engine (``gw.mpa.sector_sigma.sector_node``).
    """
    from ffi import ffi_dial_key
    from common.fft_helpers import make_kconv_klead
    key = (_mesh_key(mesh_xy), tuple(kgrid), ffi_dial_key(), int(nk_tot), q0_only)
    if key in _static_convolution_cache:
        return _static_convolution_cache[key]
    scale = -1.0 / (float(nk_tot) if q0_only else np.sqrt(float(nk_tot)))
    if q0_only:
        def prep(interaction):
            # The q = 0 row: q = 0 is its own orbit, so its wedge row is the
            # full-zone row, unfolded by the identity.
            op = interaction_operator(interaction)
            row = int(np.flatnonzero(np.asarray(op.full_rows) == 0)[0])
            return op.values[row]

        @jax.jit
        def apply(G_k, prepared, prefactor):
            return (prefactor * sigma_conv_operand(G_k)
                    * prepared[None, None, :, None, :] * scale)
    else:
        # Σ = scale · fftn(ifftn(G) · ifftn(V)): the k-convolution router
        # (nvidia-mathdx on CUDA, the FFTW gw_conv handler on cpu), one fused
        # pass that bounds the exposed Green lifetime on large scalar decks.
        # ifftn(V) is read from V's q wedge (mathdx mode 9).
        kconv = make_kconv_klead(mesh_xy, kgrid, SIGMA_CONV_G7D_SPEC, V_FFT5D_SPEC,
                                 norm='ortho', mult=scale)

        def prep(interaction):
            return wedge_prep(mesh_xy, kgrid, interaction_operator(interaction))

        def warm(op):
            # The kconv call, and the operator carrying its tables on the devices:
            # the static-Sigma jits then take them as arguments.
            wedge_kconv(mesh_xy, kgrid, op)
            return op.with_load(mesh_xy)

        @jax.jit
        def apply(G_k, prepared, prefactor):
            return prefactor * kconv.apply(sigma_conv_operand(G_k), prepared)
        conv = StaticConvolution(prep=prep, apply=apply, warm=warm)
        _static_convolution_cache[key] = conv
        return conv
    conv = StaticConvolution(prep=prep, apply=apply)
    _static_convolution_cache[key] = conv
    return conv


def lorentz_class_vertices(keys):
    """The ``(A-set, B-set)`` of one endpoint class's Lorentz blocks, in ``keys`` order.

    A class's blocks are one product ``A x B`` enumerated A-major (every
    caller builds them that way); anything else is refused, because the
    convolution's interaction operand is laid out ``(nk, mx, nA, my, nB)``.
    """
    lefts = tuple(dict.fromkeys(int(A) for A, _ in keys))
    rights = tuple(dict.fromkeys(int(B) for _, B in keys))
    if tuple((int(A), int(B)) for A, B in keys) != tuple((A, B) for A in lefts for B in rights):
        raise ValueError(f"Lorentz blocks {tuple(keys)} are not one A x B product in A-major order")
    return lefts, rights


@lru_cache(maxsize=16)
def make_lorentz_q0_product(nk_tot: int):
    """The q→0 head's Lorentz sum: a pointwise product of the full-k Green, no k-convolution.

    ``fn(G_k, interactions, prefactor, vertices)`` with ``G_k`` the unfolded
    centroid-major Green, ``interactions`` ``(nblk, nq, mx, my)`` (slot 0 is
    q = 0) and ``vertices`` the stacked ``(perm, phase)`` pairs of the blocks.
    """
    from common.gamma_matrices import gamma_apply
    scale = -1.0 / float(nk_tot)

    @jax.jit
    def product(G_k, interactions, prefactor, vertices):
        green = sigma_conv_operand(G_k)

        def add(total, block):
            interaction, (left, right) = block
            value = gamma_apply(green, *left, axis=1)
            value = gamma_apply(value, right[0], jnp.conj(right[1]), axis=3)
            return total + value * interaction[0][None, None, :, None, :], None

        sigma, _ = jax.lax.scan(add, jnp.zeros_like(green), (interactions, vertices), unroll=1)
        return prefactor * sigma * scale
    return product


@lru_cache(maxsize=16)
def _pad_to_axis_fn(window, axis: int):
    """Cached ``pad_to_axis`` for eager single-face window projection."""
    from runtime.padding import pad_to_axis
    ax = int(axis)

    def _pad(arr):
        return pad_to_axis(arr, window, axis=ax)

    return jax.jit(_pad)


@lru_cache(maxsize=16)
def _pad_window_pair_fn(window):
    """Cached ``pad_to_axis`` pair for eager two-face window projection."""
    from runtime.padding import pad_to_axis

    def _pad_pair(psi_left, psi_right):
        return (
            pad_to_axis(psi_left, window, axis=1),
            pad_to_axis(psi_right, window, axis=3),
        )

    return jax.jit(_pad_pair)


def _make_cohsex_kernels(mesh_xy: Mesh, kgrid: tuple[int, int, int],
                         nk_tot: int, *, layout: str = "face",
                         face_shape=None, k_unfold_plan=None, nb_window=None):
    """Build static SX/COH kernels on canonical faces with optional typed parent transport.

    ``nb_window`` projects only the leading output bands (the QP window), so
    Σ is born ``(nk, nb_window, nb_window)`` on its carrier; ``None`` projects
    every band."""
    if layout not in ("face", "axis"):
        raise ValueError(
            f"_make_cohsex_kernels: layout must be 'face', "
            f"got {layout!r}")
    if face_shape is None:
        raise ValueError(
            "_make_cohsex_kernels(layout='face') requires "
            "face_shape=(nk, nb_full, n_rmu, nspinor)")
    # Both checked BEFORE any FFT/FFI setup below — a bad layout argument
    # or a missing face_shape fails fast and cleanly rather than surfacing
    # as an unrelated FFI probe error from work that was about to be
    # thrown away anyway.
    from ffi import ffi_dial_key
    cache_key = (_mesh_key(mesh_xy), tuple(int(x) for x in kgrid), ffi_dial_key(),
                layout, face_shape, k_unfold_plan, nb_window)
    if cache_key in _cohsex_kernel_cache:
        return _cohsex_kernel_cache[cache_key]

    # The parent route runs the Σ τ node kernel and needs no full-k convolution.
    _convolve = (None if k_unfold_plan is not None
                 else _make_static_convolution(mesh_xy, kgrid, nk_tot))
    kernels = _make_cohsex_kernels_face(
        mesh_xy, face_shape, _convolve, k_unfold_plan=k_unfold_plan, layout=layout,
        kgrid=kgrid, nb_window=nb_window)

    _cohsex_kernel_cache[cache_key] = kernels
    return kernels


def _make_cohsex_kernels_face(mesh_xy: Mesh, face_shape, _convolve,
                              k_unfold_plan=None, layout="face", *, kgrid=None,
                              nb_window=None):
    """Contract static SX/COH and project only the requested output band window.

    The projection endpoints are cut to the window's mesh carrier
    (``ppm_sigma.sigma_band_axis``, the MPA Σ's own), so the Σ this returns
    is ``(nk, carrier, carrier)`` at ``P(None,'x','y')``: the consumer's
    replication holds the window, never the ``nb_full²`` band square."""
    from distrib_la import gemm_plan
    from common.contract_bands import contract_bands_block_reshard
    from runtime.padding import pad_to_axis

    nk, nb_full, n_rmu, ns = (int(v) for v in face_shape)
    window = None
    if nb_window is not None:
        from .ppm_sigma import sigma_band_axis
        window = sigma_band_axis(int(nb_window), mesh_xy, ansatz="static")
    band_extent = None if window is None else window.carrier

    _windowed_pair = None if window is None else _pad_window_pair_fn(window)
    _windowed_left = None if window is None else _pad_to_axis_fn(window, 1)

    def _window_noop(psi_left, psi_right) -> bool:
        return (window is None
                or (int(window.logical) == int(window.carrier)
                    and int(psi_left.shape[1]) == int(window.carrier)
                    and (psi_right is None or int(psi_right.shape[3]) == int(window.carrier))))

    def _windowed(psi_left, psi_right):
        """The projection endpoints cut to the output window (bands on axes 1 and 3)."""
        if _window_noop(psi_left, psi_right):
            return psi_left, psi_right
        return (pad_to_axis(psi_left, window, axis=1),
                None if psi_right is None else pad_to_axis(psi_right, window, axis=3))

    def _windowed_eager(psi_left, psi_right):
        if _window_noop(psi_left, psi_right):
            return psi_left, psi_right
        if psi_right is None:
            return _windowed_left(psi_left), None
        return _windowed_pair(psi_left, psi_right)

    from common.collectives import (device_put_process_local,
                                    device_put_process_local_cached)
    _rep_sh = NamedSharding(mesh_xy, P())

    if k_unfold_plan is not None:
        # The Σ τ node's own kernel (ppm_tau_kernel._sigma_subtile_kernel) at τ = 0
        # with the static interaction in place of W(τ): the parent Green on each
        # row pass's band-complete ψ rows (one local GEMM), the interaction read
        # from its q wedge fused directly into mathdx mode 7 (LRX_M7W: zero W_R
        # HBM materialization), both load tables passed as device operands (no
        # table constants in the program), and the band projection summed over
        # the passes.  Static weights are real, so the antiunitary partner is
        # conj(G), read on the load: no partner tile.
        from ffi import _services
        _services.ensure_on_path()
        from symmetry_maps import unfold_file_wedge_band_operator, unfold_file_wedge_to_full_bz
        from .ppm_tau_kernel import _get_sigma_kij_kernel, sigma_kconv_tables, sigma_pass_price
        _sym = k_unfold_plan.sym
        _face_shape = tuple(int(v) for v in face_shape)
        _nk_full = int(_sym.nk_tot)

        static_nodes = {}
        static_compiled = {}
        static_subtile_nodes = {}
        static_shared_g_nodes = {}

        def _compile_cached(node, args):
            ckey = (node, _compile_arg_sig(args))
            compiled = static_compiled.get(ckey)
            if compiled is None:
                compiled = static_compiled[ckey] = node.lower(*args).compile()
            return compiled

        def _static_kij_kernel(q_wedge_obj, eff_nb: int, chosen_sum_layout,
                               pole_slab_spec=None):
            return _get_sigma_kij_kernel(
                mesh_xy=mesh_xy, kgrid=kgrid, layout=layout,
                face_shape=(_face_shape[0], int(eff_nb), _face_shape[2], _face_shape[3]),
                face_band_extent=(nb_full if band_extent is None else band_extent),
                k_unfold_plan=k_unfold_plan, q_wedge=q_wedge_obj, static=True,
                sum_layout=chosen_sum_layout, pole_slab_spec=pole_slab_spec,
            )

        def _get_shared_g_static_node(chosen_sum_layout, q_wedge_obj, eff_nb: int,
                                      nb_fin: int, *, left_is_nmu: bool = False):
            """Cached multi-interaction static Sigma kernel delegating to ``_sigma_subtile_kernel``."""
            key = (chosen_sum_layout, bool(left_is_nmu), q_wedge_obj.wedge_key(), int(eff_nb), int(nb_fin))
            hit = static_shared_g_nodes.get(key)
            if hit is not None:
                return hit
            from distrib_la import cuda_lhs_jit
            kernel = _static_kij_kernel(q_wedge_obj, eff_nb, chosen_sum_layout)
            shared_fn = (
                kernel._static_shared_g_kernel_nmu
                if (left_is_nmu and hasattr(kernel, "_static_shared_g_kernel_nmu"))
                else kernel._static_shared_g_kernel
            )
            _static_jit = (partial(cuda_lhs_jit, mesh_xy)
                           if chosen_sum_layout == "face" else jax.jit)

            def _node_body(operands, weights_m, w_tuple, w_load, g_load_a):
                diags_par = shared_fn(*operands, weights_m, w_tuple, w_load, g_load_a)
                par_k = jnp.moveaxis(diags_par[..., :nb_fin], 2, 0)
                return jnp.moveaxis(unfold_file_wedge_to_full_bz(_sym, par_k), 0, 2)

            node = _static_jit(_node_body, out_shardings=NamedSharding(mesh_xy, P()))
            hit = static_shared_g_nodes[key] = (node, int(sigma_pass_price(kernel)["scratch"]))
            return hit

        def _resident_2d_plan(interaction, eff_nb: int, sum_layout, wfns, _force_subtile_2d,
                              *, room_bytes: int | None = None):
            if sum_layout == "face":
                return None
            plan = _choose_static_subtile_plan(
                interaction, eff_nb, sum_layout, _force_subtile_2d=_force_subtile_2d,
                has_psi_mun=_wfns_has_psi_mun(wfns), resident=True,
                room_bytes=room_bytes,
            )
            return plan if (plan is not None and plan.is_2d_axis) else None

        def _choose_static_subtile_plan(interaction, eff_nb: int, sum_layout, *,
                                        _force_subtile_2d: tuple[int, int] | None = None,
                                        has_psi_mun: bool = True,
                                        resident: bool = False,
                                        room_bytes: int | None = None):
            """Select a 2D ``(μ_b, ν_c)`` ``"axis"`` or 1D ``"face"`` static sub-tile plan.

            Delegates directly to :func:`gw.ppm_tau_kernel.choose_sigma_subtile_plan`
            (with ``static=True``) so PPM/MPA, tangential, and static COHSEX/Sigma_x
            share one canonical sub-tile planner.  Returns ``None`` when neither
            row nor column orbit cuts exist or ``_force_subtile_2d=(1, 1)``,
            triggering the exact 1-q streaming fallback.
            """
            from .ppm_tau_kernel import choose_sigma_subtile_plan, plan_sigma_subtile_2d

            kgrid_t = tuple(int(v) for v in kgrid)
            n_par, _, n_mu_g, ns_g = _face_shape
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            eff_fshape = (n_par, int(eff_nb), n_mu_g, ns_g)
            eff_band_ext = nb_full if band_extent is None else band_extent
            if sum_layout == "face":
                if _force_subtile_2d is None:
                    return None
                req_r, req_c = int(_force_subtile_2d[0]), int(_force_subtile_2d[1])
                if req_r <= 1 and req_c <= 1:
                    return None
                return plan_sigma_subtile_2d(
                    k_unfold_plan=k_unfold_plan, q_wedge=interaction,
                    face_shape=eff_fshape, face_band_extent=eff_band_ext,
                    mesh_xy=mesh_xy, kgrid=kgrid_t,
                    target_row_slabs=min(max(1, n_mu_g // px), max(1, req_r)),
                    target_col_slabs=1, sum_layout="face", subtile_psi=False, static=True,
                )
            f_bytes = (
                (2.0 if has_psi_mun else 1.0)
                * 16.0 * float(n_par) * float(nb_full) * float(ns_g) * float(n_mu_g)
                / float(px * py)
            )
            from lxkit import memory as _lx_mem_coh
            if room_bytes is not None:
                live_room = float(_lx_mem_coh.bucket(max(0, int(room_bytes))))
            else:
                live_room = (
                    float(_lx_mem_coh.bucket(_lx_mem_coh.room(bucketed=True)))
                    if _lx_mem_coh.run() else None
                )
            if resident:
                q_face_b = 16.0 * float(interaction.n_wedge) * float(n_mu_g) * float(n_mu_g) / float(px * py)
                return choose_sigma_subtile_plan(
                    mesh_xy=mesh_xy, kgrid=kgrid_t, k_unfold_plan=k_unfold_plan,
                    q_wedge=interaction, face_shape=eff_fshape, face_band_extent=eff_band_ext,
                    n_q_pole=int(interaction.n_wedge), F_bytes=f_bytes + q_face_b,
                    live_room_bytes=live_room, poles_on_host=False, poles_can_spill=False,
                    pole_bytes_override=0.0, static=True, _force_subtile_2d=_force_subtile_2d,
                )
            return choose_sigma_subtile_plan(
                mesh_xy=mesh_xy, kgrid=kgrid_t, k_unfold_plan=k_unfold_plan,
                q_wedge=interaction, face_shape=eff_fshape, face_band_extent=eff_band_ext,
                n_q_pole=int(interaction.n_wedge), F_bytes=f_bytes,
                live_room_bytes=live_room, poles_on_host=True, static=True,
                _force_subtile_2d=_force_subtile_2d,
            )

        @lru_cache(maxsize=16)
        def _finalize_parent_program(nb_fin: int | None):
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            if nb_fin is None:
                @jax.jit
                def _fin(parent_rows, pref, _diag):
                    return pref * unfold_file_wedge_band_operator(
                        _sym, parent_rows, trs_rule="transpose")
                return _fin
            can_shard = (nb_fin % px == 0 and nb_fin % py == 0)
            out_sh = NamedSharding(
                mesh_xy, P(None, "x", "y") if can_shard else P(None, None, None))

            @partial(jax.jit, out_shardings=out_sh)
            def _fin(parent_rows, pref, diag_kn):
                out = pref * unfold_file_wedge_band_operator(
                    _sym, parent_rows, trs_rule="transpose")
                out = out[:, :nb_fin, :nb_fin]
                if can_shard:
                    out = jax.lax.with_sharding_constraint(out, out_sh)
                    return _add_diag_head_kernel(mesh_xy, True)(out, diag_kn)
                idx = jnp.arange(nb_fin)
                return out.at[:, idx, idx].add(diag_kn.astype(out.dtype))
            return _fin

        def _get_subtile_parent_node(chosen_sum_layout, q_wedge_obj, eff_nb: int,
                                     pole_slab_spec, *, has_col_spec: bool,
                                     left_is_nmu: bool = False):
            key = (
                chosen_sum_layout,
                bool(left_is_nmu),
                q_wedge_obj.wedge_key(),
                int(eff_nb),
                pole_slab_spec,
                bool(has_col_spec),
            )
            node = static_subtile_nodes.get(key)
            if node is None:
                kernel = _static_kij_kernel(
                    q_wedge_obj, eff_nb, chosen_sum_layout, pole_slab_spec=pole_slab_spec)
                k_exec = kernel.for_left_nmu(left_is_nmu) if hasattr(kernel, "for_left_nmu") else kernel
                from distrib_la import cuda_lhs_jit
                _sjit = (partial(cuda_lhs_jit, mesh_xy)
                         if chosen_sum_layout == "face" else jax.jit)
                if pole_slab_spec is None:
                    @_sjit
                    def _node(operands, weights, w_tile, w_load, g_load_a):
                        zero = jnp.zeros((), jnp.float64)
                        return k_exec(
                            *operands, jnp.zeros(weights.shape, jnp.float64), weights,
                            zero, zero, w_tile, None, w_load, g_load_a)
                elif has_col_spec:
                    @_sjit
                    def _node(operands, weights, w_tile, w_load, g_load_a, slab_win, col_spec):
                        zero = jnp.zeros((), jnp.float64)
                        return k_exec(
                            *operands, jnp.zeros(weights.shape, jnp.float64), weights,
                            zero, zero, w_tile, None, w_load, g_load_a,
                            slab_windows=slab_win, col_spec=col_spec)
                else:
                    @_sjit
                    def _node(operands, weights, w_tile, w_load, g_load_a, slab_win):
                        zero = jnp.zeros((), jnp.float64)
                        return k_exec(
                            *operands, jnp.zeros(weights.shape, jnp.float64), weights,
                            zero, zero, w_tile, None, w_load, g_load_a,
                            slab_windows=slab_win, col_spec=None)
                node = static_subtile_nodes[key] = _node
            return node

        def _emit_static_layout_receipt(label: str | None, detail: str, *, cache=None) -> None:
            if not label:
                return
            if cache is not None:
                if cache.get("_layout_logged"):
                    return
                cache["_layout_logged"] = True
            from .production_report import log_stage_row
            log_stage_row("layout", f"{label}: {detail}")

        def _parent_sigma_host_batch(wfns, entries, interaction, g_load, *,
                                     sum_layout=None, nb_sum=None,
                                     _force_subtile_2d: tuple[int, int] | None = None,
                                     receipt_label: str | None = "COHSEX",
                                     plan_2d_override=None,
                                     resident_source: bool = False,
                                     room_bytes: int | None = None):
            """Evaluate one or more static weight sets against a host-staged interaction.

            Streams ``(μ_b, ν_c)`` 2D sub-tiles (``"axis"`` or 1D row-slab ``"face"``) or
            falls back to exact 1-q streaming when no orbit cuts exist — full ``(Q, μ, μ)``
            is NEVER materialized on GPU.
            """
            from .sigma_dispatch import _shares_buffer
            from .subtile_stream import (
                prepare_green_operands,
                prepare_subtile_2d_gather_programs,
            )

            eff_nb = nb_full if nb_sum is None else int(nb_sum)
            w_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
            src = _as_static_subtile_source(interaction.values, mesh_xy)
            plan_2d = (
                plan_2d_override if plan_2d_override is not None else
                None
                if (getattr(src, "prefer_1q_stream", False) and _force_subtile_2d is None)
                else _choose_static_subtile_plan(
                    interaction, eff_nb, sum_layout, _force_subtile_2d=_force_subtile_2d,
                    has_psi_mun=_wfns_has_psi_mun(wfns), room_bytes=room_bytes,
                )
            )
            g_mun, g_nmu, proj_nmu, proj_mun, sliced = _slice_green_faces_if_needed(
                wfns, eff_nb, nb_full, mesh_xy)

            n_entries = len(entries)
            totals: list[jax.Array | None] = [None] * n_entries
            try:
                if plan_2d is not None:
                    from .subtile_stream import is_psi_nmu_sharding
                    has_col = (plan_2d.n_col_slabs > 1)
                    node = _get_subtile_parent_node(
                        plan_2d.sum_layout, interaction, eff_nb, plan_2d.spec,
                        has_col_spec=has_col,
                        left_is_nmu=bool(plan_2d.sum_layout == "face" and is_psi_nmu_sharding(g_mun)),
                    )
                    if plan_2d.is_2d_axis:
                        _src_tag = "resident" if resident_source else "host-spill"
                        _emit_static_layout_receipt(
                            receipt_label,
                            f"axis ({plan_2d.n_row_slabs}x{plan_2d.n_col_slabs} sub-tiles, "
                            f"S={plan_2d.S_rows}x{plan_2d.S_cols}, {_src_tag})",
                        )
                        _ns = int(_face_shape[3])
                        _proj_nb = int(nb_full if window is None else window.carrier)
                        _proj_logical = int(nb_full if window is None else window.logical)
                        _shared_proj, col_gather, row_gather, proj_xr_src, proj_yn_src, _owned_proj = (
                            prepare_subtile_2d_gather_programs(
                                wfns, mesh_xy,
                                S_rows=plan_2d.S_rows, S_cols=plan_2d.S_cols, ns=_ns,
                                proj_nb=_proj_nb, proj_logical=_proj_logical,
                                shared_proj_ok=(eff_nb >= _proj_logical),
                                pad_single_face_fn=lambda nmu, lay: _pad_proj_faces_program(
                                    mesh_xy, window, lay, single_face=True,
                                )(nmu),
                                pad_two_face_fn=lambda mun, nmu, lay: _pad_proj_faces_program(
                                    mesh_xy, window, lay,
                                )(mun, nmu),
                            )
                        )
                        try:
                            for c_idx in range(plan_2d.n_col_slabs):
                                cs = int(plan_2d.col_starts[c_idx])
                                clo, chi = (int(v) for v in plan_2d.col_spans[c_idx])
                                cs_d = device_put_process_local_cached(np.int32(cs), _rep_sh)
                                clo_d = device_put_process_local_cached(np.int32(clo), _rep_sh)
                                chi_d = device_put_process_local_cached(np.int32(chi), _rep_sh)
                                if _shared_proj:
                                    psi_right_c, proj_right_c = col_gather(g_nmu, cs_d, clo_d, chi_d)
                                else:
                                    psi_right_c, proj_right_c = col_gather(
                                        g_nmu, proj_yn_src, cs_d, clo_d, chi_d)
                                col_spec_dev = (
                                    device_put_process_local(
                                        np.asarray([cs, clo, chi], dtype=np.int32), _rep_sh)
                                    if has_col else None
                                )
                                try:
                                    for b_idx in range(plan_2d.n_row_slabs):
                                        rs = int(plan_2d.row_starts[b_idx])
                                        rs_d = device_put_process_local_cached(np.int32(rs), _rep_sh)
                                        if _shared_proj:
                                            psi_left_b, proj_left_b = row_gather(g_mun, rs_d)
                                        else:
                                            psi_left_b, proj_left_b = row_gather(
                                                g_mun, proj_xr_src, rs_d)
                                        w_bc = None
                                        slab_win_dev = device_put_process_local(
                                            plan_2d.row_windows[b_idx], _rep_sh)
                                        try:
                                            w_bc = src.read_subtile_3d(
                                                rs, plan_2d.S_rows, cs, plan_2d.S_cols, w_sh)
                                            ops_bc = (psi_left_b, psi_right_c, proj_left_b, proj_right_c)
                                            for ei, (w_dev, _p, _nf, _dg) in enumerate(entries):
                                                if has_col:
                                                    part = node(
                                                        ops_bc, w_dev, w_bc, interaction.load,
                                                        g_load, slab_win_dev, col_spec_dev)
                                                else:
                                                    part = node(
                                                        ops_bc, w_dev, w_bc, interaction.load,
                                                        g_load, slab_win_dev)
                                                totals[ei] = part if totals[ei] is None else (totals[ei] + part)
                                            jax.block_until_ready(totals)
                                        finally:
                                            for _arr in (w_bc, psi_left_b, proj_left_b, slab_win_dev):
                                                if (isinstance(_arr, jax.Array)
                                                        and not _arr.is_deleted()
                                                        and _arr is not interaction.values):
                                                    _arr.delete()
                                            del w_bc, psi_left_b, proj_left_b, slab_win_dev
                                finally:
                                    for _arr in (psi_right_c, proj_right_c, col_spec_dev):
                                        if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                            _arr.delete()
                                    del psi_right_c, proj_right_c, col_spec_dev
                        finally:
                            for _src_arr in _owned_proj:
                                if (isinstance(_src_arr, jax.Array)
                                        and not _src_arr.is_deleted()
                                        and not _shares_buffer(_src_arr, g_mun, g_nmu, proj_nmu, proj_mun)):
                                    _src_arr.delete()
                            gc.collect()
                    else:
                        # 1D row-slab "face" fallback: borrow canonical faces, stream S_rows strips of W.
                        _emit_static_layout_receipt(
                            receipt_label,
                            f"face ({plan_2d.n_row_slabs} row-slabs, host-spill)",
                        )
                        proj_l, proj_r = _windowed_eager(proj_nmu, proj_mun)
                        proj_l_ax = proj_r_ax = None
                        try:
                            from .subtile_stream import green_operand_program
                            proj_l_ax, proj_r_ax = green_operand_program(mesh_xy, "face")(
                                g_mun, g_nmu, proj_l, proj_r)
                            ops_face = (g_mun, g_nmu, proj_l_ax, proj_r_ax)
                            for b_idx in range(plan_2d.n_row_slabs):
                                rs = int(plan_2d.row_starts[b_idx])
                                slab_win_dev = device_put_process_local(
                                    plan_2d.row_windows[b_idx], _rep_sh)
                                w_b = None
                                try:
                                    w_b = src.read_subtile_3d(
                                        rs, plan_2d.S_rows, 0, plan_2d.S_cols, w_sh)
                                    for ei, (w_dev, _p, _nf, _dg) in enumerate(entries):
                                        part = node(
                                            ops_face, w_dev, w_b, interaction.load,
                                            g_load, slab_win_dev)
                                        totals[ei] = part if totals[ei] is None else (totals[ei] + part)
                                    jax.block_until_ready(totals)
                                finally:
                                    for _arr in (w_b, slab_win_dev):
                                        if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                            _arr.delete()
                                    del w_b, slab_win_dev
                        finally:
                            for _arr in (proj_l_ax, proj_r_ax):
                                if (isinstance(_arr, jax.Array) and not _arr.is_deleted()
                                        and not _shares_buffer(_arr, proj_nmu, proj_mun, g_mun, g_nmu, proj_l, proj_r)):
                                    _arr.delete()
                            for _arr in (proj_l, proj_r):
                                if (isinstance(_arr, jax.Array) and not _arr.is_deleted()
                                        and not _shares_buffer(_arr, proj_nmu, proj_mun, g_mun, g_nmu)):
                                    _arr.delete()
                            gc.collect()
                else:
                    # 1-q streaming fallback (e.g. indivisible single orbit with zero row/col cuts).
                    n_w_tot = int(interaction.n_wedge)
                    active_qs = getattr(src, "active_q_indices", None)
                    q_list = list(range(n_w_tot)) if active_qs is None else [int(q) for q in active_qs]
                    q_wedge_1q = dataclasses.replace(
                        interaction,
                        values=None,
                        load=None,
                        irr_idx=np.zeros(int(interaction.irr_idx.shape[0]), dtype=np.int32),
                        q_irr_frac=np.asarray(interaction.q_irr_frac[:1]),
                        full_rows=np.asarray(interaction.full_rows[:1], dtype=np.int32),
                        trs_rule="conj",
                    )
                    mask_1q_fn = _mask_w_load_1q_program(mesh_xy)
                    proj_l_1q, proj_r_1q = _windowed_eager(proj_nmu, proj_mun)
                    faces = (g_mun, g_nmu, proj_l_1q, proj_r_1q)
                    chosen_lay = "face" if sum_layout == "face" else None

                    def _build_1q(lay_choice, prepared_ops):
                        from .subtile_stream import is_psi_nmu_sharding
                        nd = _get_subtile_parent_node(
                            lay_choice, q_wedge_1q, eff_nb, None, has_col_spec=False,
                            left_is_nmu=bool(lay_choice == "face" and is_psi_nmu_sharding(prepared_ops[0])),
                        )
                        kern = _static_kij_kernel(q_wedge_1q, eff_nb, lay_choice)
                        w_abs = jax.ShapeDtypeStruct(
                            (1, _face_shape[2], _face_shape[2]), jnp.complex128, sharding=w_sh)
                        w_dev0 = entries[0][0]
                        args_1q = (prepared_ops, w_dev0, w_abs, interaction.load, g_load)
                        ckey_1q = (nd, _compile_arg_sig(args_1q))
                        compiled_1q = _STATIC_1Q_COMPILED.get(ckey_1q)
                        if compiled_1q is None:
                            compiled_1q = _STATIC_1Q_COMPILED[ckey_1q] = nd.lower(*args_1q).compile()
                        return compiled_1q, [compiled_1q], int(sigma_pass_price(kern)["scratch"])

                    prepared_1q = ()
                    try:
                        chosen_1q_lay, prepared_1q, compiled_1q = prepare_green_operands(
                            faces, mesh_xy, _build_1q, label="Sigma_1q",
                            _force_layout=chosen_lay,
                            room_bytes=room_bytes,
                        )
                        _emit_static_layout_receipt(
                            receipt_label, f"{chosen_1q_lay} (1-q host-spill)",
                        )
                        _src_sess = (
                            src.open_session(q_order=q_list)
                            if hasattr(src, "open_session") else contextlib.nullcontext()
                        )
                        with _src_sess:
                            for q_idx in q_list:
                                iq_d = device_put_process_local_cached(np.int32(q_idx), _rep_sh)
                                row_1q, lsrc_1q = mask_1q_fn(interaction.load.row, interaction.load.lsrc, iq_d)
                                w_load_iq = interaction.load._replace(row=row_1q, lsrc=lsrc_1q)
                                w_1q = None
                                try:
                                    w_1q = src.read_1q_3d(q_idx, w_sh)
                                    for ei, (w_dev, _p, _nf, _dg) in enumerate(entries):
                                        part = compiled_1q(prepared_1q, w_dev, w_1q, w_load_iq, g_load)
                                        totals[ei] = part if totals[ei] is None else (totals[ei] + part)
                                    jax.block_until_ready(totals)
                                finally:
                                    for _arr in (w_1q, row_1q, lsrc_1q):
                                        if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                            _arr.delete()
                                    del w_1q, w_load_iq, row_1q, lsrc_1q
                    finally:
                        for _arr in prepared_1q:
                            if (isinstance(_arr, jax.Array) and not _arr.is_deleted()
                                    and not _shares_buffer(_arr, g_mun, g_nmu, proj_nmu, proj_mun, proj_l_1q, proj_r_1q)):
                                _arr.delete()
                        for _arr in (proj_l_1q, proj_r_1q):
                            if (isinstance(_arr, jax.Array) and not _arr.is_deleted()
                                    and not _shares_buffer(_arr, g_mun, g_nmu, proj_nmu, proj_mun)):
                                _arr.delete()
                        del prepared_1q
                    if not q_list:
                        nb_sig_g = int(nb_full if band_extent is None else band_extent)
                        z_par = device_put_process_local(
                            np.zeros((int(_face_shape[0]), nb_sig_g, nb_sig_g), dtype=np.complex128),
                            NamedSharding(mesh_xy, P(None, "x", "y")),
                        )
                        totals = [z_par] * n_entries
            finally:
                if sliced is not None:
                    for arr in sliced:
                        if isinstance(arr, jax.Array) and not arr.is_deleted():
                            arr.delete()
                    del sliced

            outs = []
            for tot, (_w_dev, pref_v, nb_fin, diag_dev) in zip(totals, entries):
                pref_d = device_put_process_local_cached(np.float64(pref_v), _rep_sh)
                outs.append(_finalize_parent_program(nb_fin)(tot, pref_d, diag_dev))
            return outs

        def _parent_sigma(wfns, weights, interaction, prefactor, g_load, *,
                          finalize_nb=None, head_diag=None, green_cache=None,
                          sum_layout=None, nb_sum=None, _force_subtile_2d=None,
                          receipt_label: str | None = None,
                          room_bytes: int | None = None):
            """One admitted static node, sharing the dynamic sum-band layout chooser."""
            from .subtile_stream import prepare_green_operands
            nb_fin = None if finalize_nb is None else int(finalize_nb)
            eff_nb = nb_full if nb_sum is None else int(nb_sum)
            pref_dev = device_put_process_local_cached(np.float64(prefactor), _rep_sh)
            if nb_fin is None:
                diag_dev = device_put_process_local_cached(np.empty((0, 0), np.complex128), _rep_sh)
            elif head_diag is None:
                diag_dev = device_put_process_local_cached(
                    np.zeros((_nk_full, nb_fin), np.complex128),
                    NamedSharding(mesh_xy, P(None, None)))
            else:
                diag_dev = _prepare_diag_head(head_diag, nk_tot=_nk_full, mesh_xy=mesh_xy)

            if _is_host_interaction(interaction):
                _lbl = receipt_label if receipt_label is not None else "COHSEX"
                return _parent_sigma_host_batch(
                    wfns,
                    [(weights, float(prefactor), nb_fin, diag_dev)],
                    interaction,
                    g_load,
                    sum_layout=sum_layout,
                    nb_sum=eff_nb,
                    _force_subtile_2d=_force_subtile_2d,
                    receipt_label=_lbl,
                    room_bytes=room_bytes,
                )[0]

            def build(chosen_sum_layout, prepared):
                from .subtile_stream import is_psi_nmu_sharding
                left_is_nmu = bool(chosen_sum_layout == "face" and is_psi_nmu_sharding(prepared[0]))
                key = (chosen_sum_layout, left_is_nmu, interaction.wedge_key(), nb_fin, eff_nb)
                if key not in static_nodes:
                    kernel = _static_kij_kernel(interaction, eff_nb, chosen_sum_layout)
                    k_exec = kernel.for_left_nmu(left_is_nmu) if hasattr(kernel, "for_left_nmu") else kernel
                    from distrib_la import cuda_lhs_jit
                    _static_jit = (partial(cuda_lhs_jit, mesh_xy)
                                   if chosen_sum_layout == "face" else jax.jit)
                    if nb_fin is None:
                        @_static_jit
                        def node(operands, weights, interaction, g_load, pref, _diag):
                            zero = jnp.zeros((), jnp.float64)
                            parent_rows = k_exec(
                                *operands, jnp.zeros(weights.shape, jnp.float64), weights,
                                zero, zero, interaction.values, None, interaction.load, g_load)
                            return pref * unfold_file_wedge_band_operator(
                                _sym, parent_rows, trs_rule="transpose")
                    else:
                        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
                        can_shard = (nb_fin % px == 0 and nb_fin % py == 0)
                        out_sh = NamedSharding(
                            mesh_xy, P(None, "x", "y") if can_shard else P(None, None, None))

                        @partial(_static_jit, out_shardings=out_sh)
                        def node(operands, weights, interaction, g_load, pref, diag_kn):
                            zero = jnp.zeros((), jnp.float64)
                            parent_rows = k_exec(
                                *operands, jnp.zeros(weights.shape, jnp.float64), weights,
                                zero, zero, interaction.values, None, interaction.load, g_load)
                            out = pref * unfold_file_wedge_band_operator(
                                _sym, parent_rows, trs_rule="transpose")
                            out = out[:, :nb_fin, :nb_fin]
                            if can_shard:
                                out = jax.lax.with_sharding_constraint(out, out_sh)
                                return _add_diag_head_kernel(mesh_xy, True)(out, diag_kn)
                            idx = jnp.arange(nb_fin)
                            return out.at[:, idx, idx].add(diag_kn.astype(out.dtype))
                    static_nodes[key] = (node, int(sigma_pass_price(kernel)["scratch"]))
                node, native = static_nodes[key]
                args = (prepared, weights, interaction, g_load, pref_dev, diag_dev)
                compiled = _compile_cached(node, args)
                return compiled, [compiled], native

            cache_hit = (
                green_cache is not None
                and "layout" in green_cache
                and green_cache.get("nb_sum", nb_full) == eff_nb
                and (sum_layout is None or green_cache["layout"] == sum_layout)
            )
            if cache_hit:
                compiled, _, _ = build(green_cache["layout"], green_cache["prepared"])
                prepared = green_cache["prepared"]
                return compiled(prepared, weights, interaction, g_load, pref_dev, diag_dev)

            _plan_res_2d = _resident_2d_plan(
                interaction, eff_nb, sum_layout, wfns, _force_subtile_2d,
                room_bytes=room_bytes)
            if _plan_res_2d is not None:
                _lbl = receipt_label if receipt_label is not None else "COHSEX"
                return _parent_sigma_host_batch(
                    wfns,
                    [(weights, float(prefactor), nb_fin, diag_dev)],
                    interaction,
                    g_load,
                    sum_layout=sum_layout,
                    nb_sum=eff_nb,
                    _force_subtile_2d=_force_subtile_2d,
                    receipt_label=_lbl,
                    plan_2d_override=_plan_res_2d,
                    resident_source=True,
                    room_bytes=room_bytes,
                )[0]

            g_mun, g_nmu, proj_nmu, proj_mun, sliced = _slice_green_faces_if_needed(
                wfns, eff_nb, nb_full, mesh_xy)
            try:
                faces = (g_mun, g_nmu, *_windowed_eager(proj_nmu, proj_mun))
                chosen_layout, prepared, compiled = prepare_green_operands(
                    faces, mesh_xy, build, label="Sigma", _force_layout=sum_layout,
                    room_bytes=room_bytes)
                _emit_static_layout_receipt(
                    receipt_label if receipt_label is not None else "COHSEX",
                    f"{chosen_layout} (resident)",
                    cache=green_cache,
                )
                if green_cache is not None:
                    green_cache["layout"] = chosen_layout
                    green_cache["prepared"] = prepared
                    green_cache["nb_sum"] = eff_nb
                return compiled(prepared, weights, interaction, g_load, pref_dev, diag_dev)
            finally:
                if sliced is not None and green_cache is None:
                    for arr in sliced:
                        if isinstance(arr, jax.Array) and not arr.is_deleted():
                            arr.delete()
                    del sliced

        def _with_tables(op):
            """The interaction with its conj-rule load tables on the devices, and the
            Green's mode-7 tables (both jit arguments, placed once per run)."""
            if op.trs_rule != "conj":
                raise ValueError(f"static Sigma reads a Hermitian interaction by the conj "
                                 f"rule; got trs_rule={op.trs_rule!r}")
            return op.with_load(mesh_xy), sigma_kconv_tables(mesh_xy, k_unfold_plan)

        def _occupied_weights_host(wfns, Gij):
            pad_w = _occ_diag_host_pad(Gij, int(wfns.slices.nb_sigma), nb_full)
            return np.ascontiguousarray(k_unfold_plan.parent_rows(pad_w))

        def coh_weights(wfns, *, ri_bands=None):
            s = wfns.slices
            bands = (s.sigma_sum if ri_bands is None
                     else slice(int(ri_bands[0]), int(ri_bands[1])))
            n_par, nb_p = (int(v) for v in wfns.green_parent.enk.shape)
            lo = int(bands.start or 0)
            hi = int(bands.stop if bands.stop is not None else nb_p)
            row = ((np.arange(nb_p) >= lo) & (np.arange(nb_p) < hi)).astype(np.float64)
            mask = np.broadcast_to(row[None, :], (n_par, nb_p)).copy()
            return device_put_process_local_cached(mask, _rep_sh)

        def warmed_sx(wfns, Gij, W_q, *, finalize_nb=None, head_diag=None,
                      green_cache=None, sum_layout=None, _force_subtile_2d=None,
                      receipt_label: str | None = "Sigma_x"):
            W, g_load = _with_tables(interaction_operator(W_q))
            parent_w = _occupied_weights_host(wfns, Gij)
            is_host = _is_host_interaction(W)
            nb_sum = None
            # Host-staged streaming never reads or populates ``green_cache``;
            # always trim to the active occupied band ceiling on host-staged W
            # (or whenever green_cache is None) to avoid gathering/GEMMing empty bands.
            if green_cache is None or is_host:
                nb_cand = _active_band_ceiling(parent_w, nb_full, mesh_xy)
                if nb_cand < nb_full:
                    nb_sum = nb_cand
                    parent_w = np.ascontiguousarray(parent_w[:, :nb_sum])
            weights = device_put_process_local(parent_w, _rep_sh)
            return _parent_sigma(wfns, weights, W, 1.0, g_load,
                                 finalize_nb=finalize_nb, head_diag=head_diag,
                                 green_cache=(None if is_host else green_cache),
                                 sum_layout=sum_layout,
                                 nb_sum=nb_sum, _force_subtile_2d=_force_subtile_2d,
                                 receipt_label=receipt_label)

        def warmed_coh(wfns, W_q, V_q, *, ri_bands=None, finalize_nb=None, head_diag=None,
                       green_cache=None, consume_w: bool = False, sum_layout=None,
                       _force_subtile_2d=None, receipt_label: str | None = "COHSEX"):
            W, g_load = _with_tables(interaction_operator(W_q))
            return _parent_sigma(wfns, coh_weights(wfns, ri_bands=ri_bands),
                                 _hole_interaction(W, V_q, consume_w=consume_w, mesh_xy=mesh_xy),
                                 -0.5, g_load,
                                 finalize_nb=finalize_nb, head_diag=head_diag,
                                 green_cache=green_cache, sum_layout=sum_layout,
                                 _force_subtile_2d=_force_subtile_2d,
                                 receipt_label=receipt_label)

        def warmed_static_host_batch(wfns, Gij, W_q, *, include_sx: bool = True,
                                     coh_brackets=None, sum_layout=None,
                                     _force_subtile_2d=None,
                                     receipt_label: str | None = "COHSEX"):
            """Single-sweep host-streamed evaluation of SX and/or COH brackets on ``W_q``."""
            W, g_load = _with_tables(interaction_operator(W_q))
            empty_diag = device_put_process_local_cached(np.empty((0, 0), np.complex128), _rep_sh)
            raw_host = []
            if include_sx:
                raw_host.append((_occupied_weights_host(wfns, Gij), 1.0))
            if coh_brackets is not None:
                s = wfns.slices
                n_par, nb_p = (int(v) for v in wfns.green_parent.enk.shape)
                for br in coh_brackets:
                    bands = (s.sigma_sum if br is None
                             else slice(int(br[0]), int(br[1])))
                    lo = int(bands.start or 0)
                    hi = int(bands.stop if bands.stop is not None else nb_p)
                    row = ((np.arange(nb_p) >= lo) & (np.arange(nb_p) < hi)).astype(np.float64)
                    mask = np.broadcast_to(row[None, :], (n_par, nb_p)).copy()
                    raw_host.append((mask, -0.5))
            nb_sum = nb_full
            if raw_host:
                nb_cand = max(
                    _active_band_ceiling(w_arr, nb_full, mesh_xy)
                    for w_arr, _ in raw_host
                )
                if nb_cand < nb_full:
                    nb_sum = nb_cand
            entries = []
            for w_arr, pref in raw_host:
                w_use = np.ascontiguousarray(w_arr[:, :nb_sum]) if nb_sum < nb_full else w_arr
                w_dev = device_put_process_local(w_use, _rep_sh)
                entries.append((w_dev, pref, None, empty_diag))
            return _parent_sigma_host_batch(
                wfns, entries, W, g_load,
                sum_layout=sum_layout, nb_sum=nb_sum,
                _force_subtile_2d=_force_subtile_2d,
                receipt_label=receipt_label,
            )

        def warmed_stored_tail(wfns, stores, wedge, weights_list, pairs, *,
                               nb_out: int, sum_layout=None, _force_subtile_2d=None,
                               room_bytes: int | None = None):
            """Evaluate ``(p, m)`` bare-exchange diagonals for ``band_tail_electrons._stored_part``.

            * All-resident non-2D-subtiled ``stores``: ONE compiled pass sharing ``prepare_green_operands``
              (1x), ``build_G_parents`` (4x instead of 10x), and host sync (1x).
            * Host/disk-staged, mixed-tier, or 2D-subtiled ``stores``: sweeps each store ONCE across all
              its ``m`` weights (4 sweeps instead of 10), releases each store immediately, and syncs
              diagonals ONCE.
            """
            from .subtile_stream import is_psi_nmu_sharding, prepare_green_operands

            try:
                if not pairs:
                    return []
                n_w, nb_fin = len(stores), int(nb_out)
                g_load = sigma_kconv_tables(mesh_xy, k_unfold_plan)
                raw_weights = [_occupied_weights_host(wfns, g) for g in weights_list]
                eff_nb = max(_active_band_ceiling(w_arr, nb_full, mesh_xy) for w_arr in raw_weights)
                trim_weights = [
                    np.ascontiguousarray(w_arr[:, :eff_nb]) if eff_nb < nb_full else w_arr
                    for w_arr in raw_weights
                ]
                all_device = all(getattr(st, "tier", None) == "device" for st in stores)
                is_upper_tri = (
                    len(weights_list) == n_w
                    and tuple(pairs) == tuple((p, m) for p in range(n_w) for m in range(p + 1))
                )
                if all_device and is_upper_tri:
                    ops_dev = [interaction_operator(wedge.with_values(st.raw)) for st in stores]
                    op0, _ = _with_tables(ops_dev[0])
                    for op_p in ops_dev[1:]:
                        if op_p.trs_rule != "conj":
                            raise ValueError(
                                f"static Sigma reads a Hermitian interaction by the conj rule; "
                                f"got trs_rule={op_p.trs_rule!r}")
                    if _resident_2d_plan(
                        op0, eff_nb, sum_layout, wfns, _force_subtile_2d, room_bytes=room_bytes,
                    ) is None:
                        w_stack_d = device_put_process_local(
                            np.ascontiguousarray(np.stack(trim_weights, axis=0)),
                            NamedSharding(mesh_xy, P(None, None, None)),
                        )
                        w_tuple = tuple(op_p.values for op_p in ops_dev)
                        g_mun, g_nmu, proj_nmu, proj_mun, sliced = _slice_green_faces_if_needed(
                            wfns, eff_nb, nb_full, mesh_xy)

                        def _build_shared(chosen_lay, prepared):
                            left_nmu = bool(chosen_lay == "face" and is_psi_nmu_sharding(prepared[0]))
                            node, native = _get_shared_g_static_node(
                                chosen_lay, op0, eff_nb, nb_fin, left_is_nmu=left_nmu)
                            compiled = _compile_cached(
                                node, (prepared, w_stack_d, w_tuple, op0.load, g_load))
                            return compiled, [compiled], native

                        try:
                            faces = (g_mun, g_nmu, *_windowed_eager(proj_nmu, proj_mun))
                            _, prepared, compiled = prepare_green_operands(
                                faces, mesh_xy, _build_shared, label="Sigma",
                                _force_layout=sum_layout,
                                room_bytes=room_bytes,
                            )
                            diags_mp_dev = compiled(prepared, w_stack_d, w_tuple, op0.load, g_load)
                            diags_mp = np.asarray(jax.device_get(diags_mp_dev), dtype=np.float64)
                            return [diags_mp[m, p] for p, m in pairs]
                        finally:
                            if sliced is not None:
                                for arr in sliced:
                                    if isinstance(arr, jax.Array) and not arr.is_deleted():
                                        arr.delete()
                            if isinstance(w_stack_d, jax.Array) and not w_stack_d.is_deleted():
                                w_stack_d.delete()

                # Host/disk-staged, mixed-tier, or 2D-subtiled fallback: sweep each store ONCE
                # across all its m weights (4 sweeps instead of 10), release immediately, 1x sync.
                w_devs = [device_put_process_local(w_arr, _rep_sh) for w_arr in trim_weights]
                zero_diag = device_put_process_local_cached(
                    np.zeros((_nk_full, nb_fin), np.complex128),
                    NamedSharding(mesh_xy, P(None, None)),
                )
                diag_devs: list[jax.Array | None] = [None] * len(pairs)
                green_cache: dict = {}

                def _eval_store(items, raw_inter):
                    inter, _ = _with_tables(interaction_operator(raw_inter))
                    is_host = _is_host_interaction(inter)
                    plan_res = None if is_host else _resident_2d_plan(
                        inter, eff_nb, sum_layout, wfns, _force_subtile_2d, room_bytes=room_bytes)
                    if is_host or plan_res is not None:
                        entries = [(w_devs[m_idx], 1.0, nb_fin, zero_diag) for _, m_idx in items]
                        sx_list = _parent_sigma_host_batch(
                            wfns, entries, inter, g_load,
                            sum_layout=sum_layout, nb_sum=eff_nb,
                            _force_subtile_2d=_force_subtile_2d, receipt_label="",
                            plan_2d_override=plan_res, resident_source=(plan_res is not None),
                            room_bytes=room_bytes,
                        )
                    else:
                        sx_list = [
                            _parent_sigma(
                                wfns, w_devs[m_idx], inter, 1.0, g_load,
                                finalize_nb=nb_fin, head_diag=None,
                                green_cache=green_cache, sum_layout=sum_layout,
                                nb_sum=eff_nb, _force_subtile_2d=_force_subtile_2d,
                                receipt_label="", room_bytes=room_bytes,
                            )
                            for _, m_idx in items
                        ]
                    for (out_i, _), sx in zip(items, sx_list):
                        diag_devs[out_i] = _static_real_diag_device(sx, mesh_xy)
                        if isinstance(sx, jax.Array) and not sx.is_deleted():
                            sx.delete()

                try:
                    _sweep_stored_tail_stores(stores, wedge, pairs, mesh_xy, _eval_store)
                    host_all = np.asarray(jax.device_get(jnp.stack(diag_devs, axis=0)), dtype=np.float64)
                    return [host_all[i] for i in range(len(pairs))]
                finally:
                    green_cache.clear()
                    for arr in (*w_devs, *diag_devs):
                        if isinstance(arr, jax.Array) and not arr.is_deleted():
                            arr.delete()
            finally:
                for st in stores:
                    st.release()

        warmed_sx._supports_fused_finalize = True
        warmed_coh._supports_fused_finalize = True
        warmed_sx._host_batch = warmed_static_host_batch
        warmed_sx._stored_tail = warmed_stored_tail
        return warmed_sx, warmed_coh

    # Full-k faces (no parent plan): the face Green and the static convolution.
    g_plan = gemm_plan(mesh_xy, m=n_rmu * ns, k=nb_full, n=n_rmu * ns, nq=nk,
                       dtype=jnp.complex128, layout=layout)
    proj_fn = contract_bands_block_reshard(
        mesh_xy, layout=layout, face_shape=tuple(face_shape),
        face_band_extent=band_extent)

    def _project_bands(wfns, sigma_k):
        psi_left, psi_right = _windowed(wfns.psi_nmu, wfns.psi_mun)
        return _project(psi_left, psi_right, sigma_k,
                        layout=layout, face_project_fn=proj_fn)

    from distrib_la import cuda_lhs_jit
    _fullk_jit = (partial(cuda_lhs_jit, mesh_xy) if layout == "face" else jax.jit)

    @_fullk_jit
    def sigma_sx(wfns, Gij, W_q):
        """Build the occupied Green function and project it on the same states."""
        phases = _occ_diag_full(Gij, wfns.slices.nb_sigma, nb_full)
        real = not jnp.issubdtype(phases.dtype, jnp.complexfloating)
        G_occ = build_G(wfns.psi_mun, wfns.psi_nmu, phases=phases, real_weights=real,
                        layout=layout, gemm=g_plan)
        return _project_bands(wfns, _convolve(G_occ, W_q, 1.0))

    @_fullk_jit
    def sigma_coh(wfns, W_q, V_q, band_lo, band_hi):
        nb_e = int(wfns.enk.shape[1])
        idx = jnp.arange(nb_e, dtype=jnp.int32)
        mask = jnp.broadcast_to(((idx >= band_lo) & (idx < band_hi))[None, :],
                                wfns.enk.shape)
        G_ri = build_G(wfns.psi_mun, wfns.psi_nmu, phases=mask,
                       band_range=(band_lo, band_hi),
                       real_weights=True, layout=layout, gemm=g_plan)
        return _project_bands(wfns, _convolve(G_ri, _hole_interaction(W_q, V_q), -0.5))

    # The interaction's wedge kconv call is built before the jit traces (see
    # StaticConvolution.warmed); W - V unfolds by W's tables, so one kconv call
    # serves COH.
    def _fullk_1q_eval(op, run_fn):
        """1-q streaming fallback for full-k face callers passed a host-staged interaction."""
        w_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
        src = _as_static_subtile_source(op.values, mesh_xy)
        n_w_tot = int(op.n_wedge)
        active_qs = getattr(src, "active_q_indices", None)
        q_list = list(range(n_w_tot)) if active_qs is None else [int(q) for q in active_qs]
        op_with_load = op.with_load(mesh_xy)
        q_wedge_1q = dataclasses.replace(
            op,
            values=None,
            load=None,
            irr_idx=np.zeros(int(op.irr_idx.shape[0]), dtype=np.int32),
            q_irr_frac=np.asarray(op.q_irr_frac[:1]),
            full_rows=np.asarray(op.full_rows[:1], dtype=np.int32),
            trs_rule="conj",
        )
        wedge_kconv(mesh_xy, kgrid, q_wedge_1q)
        mask_1q_fn = _mask_w_load_1q_program(mesh_xy)
        total = None
        _src_sess = (
            src.open_session(q_order=q_list)
            if hasattr(src, "open_session") else contextlib.nullcontext()
        )
        with _src_sess:
            for q_idx in q_list:
                iq_d = device_put_process_local_cached(np.int32(q_idx), _rep_sh)
                row_1q, lsrc_1q = mask_1q_fn(op_with_load.load.row, op_with_load.load.lsrc, iq_d)
                w_load_iq = op_with_load.load._replace(row=row_1q, lsrc=lsrc_1q)
                w_1q = None
                try:
                    w_1q = src.read_1q_3d(q_idx, w_sh)
                    op_1q = dataclasses.replace(q_wedge_1q, values=w_1q, load=w_load_iq)
                    part = run_fn(op_1q)
                    total = part if total is None else (total + part)
                    jax.block_until_ready(total)
                finally:
                    if isinstance(w_1q, jax.Array) and not w_1q.is_deleted():
                        w_1q.delete()
                    del w_1q, w_load_iq, row_1q, lsrc_1q
        if total is None:
            nb_out = int(nb_full if band_extent is None else band_extent)
            total = device_put_process_local(
                np.zeros((nk, nb_out, nb_out), dtype=np.complex128),
                NamedSharding(mesh_xy, P(None, "x", "y")),
            )
        return total

    def warmed_sx(wfns, Gij, W_q, *, green_cache=None, sum_layout=None,
                  _force_subtile_2d=None, receipt_label: str | None = "Sigma_x"):
        del green_cache, sum_layout, _force_subtile_2d
        is_host = _is_host_interaction(W_q)
        if receipt_label:
            from .production_report import log_stage_row
            log_stage_row(
                "layout",
                f"{receipt_label}: {layout} ({'1-q host-spill' if is_host else 'resident'})",
            )
        if is_host:
            op = interaction_operator(W_q)
            return _fullk_1q_eval(op, lambda op_1q: sigma_sx(wfns, Gij, op_1q))
        return sigma_sx(wfns, Gij, _convolve.warmed(W_q))

    def warmed_coh(wfns, W_q, V_q, *, ri_bands=None, green_cache=None,
                   consume_w: bool = False, sum_layout=None, _force_subtile_2d=None,
                   receipt_label: str | None = "COHSEX"):
        del green_cache, consume_w, sum_layout, _force_subtile_2d
        s = wfns.slices
        bands = (s.sigma_sum if ri_bands is None
                 else slice(int(ri_bands[0]), int(ri_bands[1])))
        nb_e = int(wfns.enk.shape[1])
        lo_i = max(0, min(nb_e, int(bands.start or 0)))
        hi_i = max(lo_i, min(nb_e, nb_e if bands.stop is None else int(bands.stop)))
        lo = device_put_process_local_cached(np.int32(lo_i), _rep_sh)
        hi = device_put_process_local_cached(np.int32(hi_i), _rep_sh)
        is_host = _is_host_interaction(W_q) or _is_host_interaction(V_q)
        if receipt_label:
            from .production_report import log_stage_row
            log_stage_row(
                "layout",
                f"{receipt_label}: {layout} ({'1-q host-spill' if is_host else 'resident'})",
            )
        if is_host:
            op = _hole_interaction(interaction_operator(W_q), V_q, mesh_xy=mesh_xy)
            return _fullk_1q_eval(op, lambda op_1q: sigma_coh(wfns, op_1q, None, lo, hi))
        return sigma_coh(wfns, _convolve.warmed(W_q), V_q, lo, hi)

    return warmed_sx, warmed_coh


# ---------------------------------------------------------------------------
# Static head addition — q→0 band-diagonal head correction for COHSEX.
# ---------------------------------------------------------------------------

def _active_band_ceiling(parent_w: np.ndarray, nb_full: int, mesh_xy: Mesh) -> int:
    """Smallest mesh-divisible band prefix covering every nonzero occupation column."""
    active_cols = np.flatnonzero(np.any(parent_w != 0.0, axis=0))
    max_active = int(active_cols[-1]) + 1 if active_cols.size else 1
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    div = math.lcm(px, py)
    nb_pad = ((max_active + div - 1) // div) * div
    return min(nb_pad, int(nb_full))


_SLICE_BAND_TEMP_CAP_BYTES = 256 << 20


def _slice_band_chunked(
    arr_loc,
    *,
    mesh_axis: str,
    n_parts: int,
    src_n: int,
    dst_n: int,
    band_axis: int,
    cap_bytes: int = _SLICE_BAND_TEMP_CAP_BYTES,
):
    """Chunked ``ordered_psum_scatter`` along ``(k, dst_n)`` on ``band_axis`` (1=nmu, 3=mun)."""
    from lxkit import ordered_psum_scatter

    nk = int(arr_loc.shape[0])
    other_prod = int(math.prod(int(arr_loc.shape[ax]) for ax in range(1, 4) if ax != band_axis))
    nb_sum = n_parts * dst_n
    ax_i = jax.lax.axis_index(mesh_axis)
    g_n = jnp.arange(nb_sum, dtype=jnp.int32).reshape(n_parts, dst_n)
    lo_n = ax_i * src_n
    mine_n = (g_n >= lo_n) & (g_n < lo_n + src_n)
    idx_n = jnp.where(mine_n, g_n - lo_n, jnp.int32(0))

    itemsize = int(jnp.dtype(arr_loc.dtype).itemsize)
    per_d = max(1, n_parts * other_prod * itemsize)
    d_chunk = max(1, min(dst_n, int(cap_bytes // per_d)))
    n_full, rem = divmod(dst_n, d_chunk)
    z = jnp.int32(0)
    out_shape = tuple(dst_n if ax == band_axis else int(arr_loc.shape[ax]) for ax in range(4))
    out = jnp.empty(out_shape, dtype=arr_loc.dtype)

    def _scatter_chunk(gk, m_sl, i_sl):
        if band_axis == 1:
            contrib = jnp.where(
                m_sl[:, :, None, None], jnp.take(gk, i_sl, axis=0), jnp.zeros((), gk.dtype),
            )
        else:
            taken = jnp.transpose(jnp.take(gk, i_sl, axis=2), (2, 0, 1, 3))
            contrib = jnp.where(m_sl[:, None, None, :], taken, jnp.zeros((), gk.dtype))
        return ordered_psum_scatter(contrib, mesh_axis, scatter_dimension=0, tiled=False)

    def _starts(k, d0):
        return (k, d0, z, z) if band_axis == 1 else (k, z, z, d0)

    if n_full > 0:
        n_full_i32, d_chunk_i32 = jnp.int32(n_full), jnp.int32(d_chunk)

        def _step(acc, step_idx):
            k, di = step_idx // n_full_i32, step_idx % n_full_i32
            d0 = di * d_chunk_i32
            gk = jax.lax.dynamic_slice_in_dim(arr_loc, k, 1, axis=0)[0]
            part = _scatter_chunk(
                gk,
                jax.lax.dynamic_slice(mine_n, (z, d0), (n_parts, d_chunk)),
                jax.lax.dynamic_slice(idx_n, (z, d0), (n_parts, d_chunk)),
            )
            return jax.lax.dynamic_update_slice(acc, part[None, :, :, :], _starts(k, d0)), None

        out, _ = jax.lax.scan(_step, out, jnp.arange(nk * n_full, dtype=jnp.int32), unroll=1)
    if rem > 0:
        d0_rem = jnp.int32(n_full * d_chunk)
        m_rem = jax.lax.dynamic_slice(mine_n, (z, d0_rem), (n_parts, rem))
        i_rem = jax.lax.dynamic_slice(idx_n, (z, d0_rem), (n_parts, rem))

        def _step_rem(acc, k):
            gk = jax.lax.dynamic_slice_in_dim(arr_loc, k, 1, axis=0)[0]
            part = _scatter_chunk(gk, m_rem, i_rem)
            return jax.lax.dynamic_update_slice(acc, part[None, :, :, :], _starts(k, d0_rem)), None

        out, _ = jax.lax.scan(_step_rem, out, jnp.arange(nk, dtype=jnp.int32), unroll=1)
    return out


def _slice_nmu_chunked(g_nmu_loc, *, px: int, src_x: int, dst_x: int,
                       cap_bytes: int = _SLICE_BAND_TEMP_CAP_BYTES):
    """Chunked ``ordered_psum_scatter`` along ``(k, dst_x)`` with bounded temp."""
    return _slice_band_chunked(
        g_nmu_loc, mesh_axis="x", n_parts=px, src_n=src_x, dst_n=dst_x,
        band_axis=1, cap_bytes=cap_bytes,
    )


def _slice_mun_chunked(g_mun_loc, *, py: int, src_y: int, dst_y: int,
                       cap_bytes: int = _SLICE_BAND_TEMP_CAP_BYTES):
    """Chunked ``ordered_psum_scatter`` along ``(k, dst_y)`` with bounded temp."""
    return _slice_band_chunked(
        g_mun_loc, mesh_axis="y", n_parts=py, src_n=src_y, dst_n=dst_y,
        band_axis=3, cap_bytes=cap_bytes,
    )


@lru_cache(maxsize=32)
def _slice_green_faces_program(mesh_xy: Mesh, nb_full: int, nb_sum: int,
                               input_layout: str = "face", single_face: bool = False):
    """Slice ``(g_mun, g_nmu)`` (or single ``g_nmu``) to the leading ``nb_sum`` bands without gathering ``nb_full``."""
    if single_face:
        if input_layout == "axis":
            nmu_spec = P(None, None, None, "y")
            nmu_sh = NamedSharding(mesh_xy, nmu_spec)

            @partial(jax.shard_map, mesh=mesh_xy,
                     in_specs=(nmu_spec,), out_specs=nmu_spec, check_vma=False)
            def _slice_axis_1x(g_nmu_loc):
                return g_nmu_loc[:, :nb_sum, :, :]

            return jax.jit(_slice_axis_1x, in_shardings=(nmu_sh,), out_shardings=nmu_sh)

        px = int(mesh_xy.shape["x"])
        nmu_spec = P(None, "x", None, "y")
        nmu_sh = NamedSharding(mesh_xy, nmu_spec)
        src_x = int(nb_full) // px
        dst_x = int(nb_sum) // px

        @partial(jax.shard_map, mesh=mesh_xy,
                 in_specs=(nmu_spec,), out_specs=nmu_spec, check_vma=False)
        def _slice_local_1x(g_nmu_loc):
            if px == 1:
                return g_nmu_loc[:, :nb_sum, :, :]
            return _slice_nmu_chunked(g_nmu_loc, px=px, src_x=src_x, dst_x=dst_x)

        return jax.jit(_slice_local_1x, in_shardings=(nmu_sh,), out_shardings=nmu_sh)

    if input_layout == "axis":
        mun_spec = P(None, None, "x", None)
        nmu_spec = P(None, None, None, "y")
        mun_sh = NamedSharding(mesh_xy, mun_spec)
        nmu_sh = NamedSharding(mesh_xy, nmu_spec)

        @partial(jax.shard_map, mesh=mesh_xy,
                 in_specs=(mun_spec, nmu_spec), out_specs=(mun_spec, nmu_spec),
                 check_vma=False)
        def _slice_axis(g_mun_loc, g_nmu_loc):
            return g_mun_loc[:, :, :, :nb_sum], g_nmu_loc[:, :nb_sum, :, :]

        return jax.jit(_slice_axis, in_shardings=(mun_sh, nmu_sh),
                       out_shardings=(mun_sh, nmu_sh))

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    mun_spec = P(None, None, "x", "y")
    nmu_spec = P(None, "x", None, "y")
    mun_sh = NamedSharding(mesh_xy, mun_spec)
    nmu_sh = NamedSharding(mesh_xy, nmu_spec)
    src_y = int(nb_full) // py
    dst_y = int(nb_sum) // py
    src_x = int(nb_full) // px
    dst_x = int(nb_sum) // px

    @partial(jax.shard_map, mesh=mesh_xy,
             in_specs=(mun_spec, nmu_spec), out_specs=(mun_spec, nmu_spec),
             check_vma=False)
    def _slice_local(g_mun_loc, g_nmu_loc):
        if py == 1:
            mun_out = g_mun_loc[:, :, :, :nb_sum]
        else:
            mun_out = _slice_mun_chunked(g_mun_loc, py=py, src_y=src_y, dst_y=dst_y)

        if px == 1:
            nmu_out = g_nmu_loc[:, :nb_sum, :, :]
        else:
            nmu_out = _slice_nmu_chunked(g_nmu_loc, px=px, src_x=src_x, dst_x=dst_x)
        return mun_out, nmu_out

    return jax.jit(_slice_local, in_shardings=(mun_sh, nmu_sh),
                   out_shardings=(mun_sh, nmu_sh))


def _replicate_band_sigma(sigma_kij, mesh_xy: Mesh):
    """Place an already distributed N_b-class Sigma at its output seam.

    Static Sigma producers share this exact post-contraction transition.
    The operand is ``(nk, nb, nb)``, never a centroid-class response body.
    """
    return jax.lax.with_sharding_constraint(
        sigma_kij, NamedSharding(mesh_xy, P(None, None, None)))


@lru_cache(maxsize=16)
def _slice_band_sigma_kernel(mesh_xy: Mesh, nb_sigma: int, sharded: bool):
    """Slice ``[:, :nb_sigma, :nb_sigma]`` keeping ``P(None, 'x', 'y')`` when
    ``nb_sigma`` divides the 2-D mesh, else replicating to ``P(None, None, None)``."""
    spec = P(None, "x", "y") if sharded else P(None, None, None)
    return jax.jit(
        lambda s: s[:, :nb_sigma, :nb_sigma],
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def _finalize_band_sigma(sigma_kij, nb_sigma: int, mesh_xy: Mesh):
    nb = int(nb_sigma)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    can_shard = (nb % px == 0 and nb % py == 0)
    return _slice_band_sigma_kernel(mesh_xy, nb, can_shard)(sigma_kij)


@lru_cache(maxsize=16)
def _add_diag_head_kernel(mesh_xy: Mesh, sharded: bool):
    """Add a ``(nk, nb)`` diagonal head directly onto a ``(nk, nb, nb)`` operator
    without materializing a dense ``(nk, nb, nb)`` head matrix."""
    if not sharded:
        @partial(jax.jit, out_shardings=NamedSharding(mesh_xy, P(None, None, None)))
        def _add_rep(sig, diag_kn):
            idx = jnp.arange(sig.shape[-1])
            return sig.at[:, idx, idx].add(diag_kn.astype(sig.dtype))
        return _add_rep

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])

    @partial(jax.shard_map, mesh=mesh_xy,
             in_specs=(P(None, "x", "y"), P(None, None)),
             out_specs=P(None, "x", "y"), check_vma=False)
    def _add_local(sig_loc, diag_kn):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        lm, ln = sig_loc.shape[1], sig_loc.shape[2]
        if px == py and lm == ln:
            idx = jnp.arange(lm)
            g = ix * lm + idx
            d_loc = jnp.take(diag_kn, g, axis=1).astype(sig_loc.dtype)
            d_loc = jnp.where(ix == iy, d_loc, jnp.zeros_like(d_loc))
            return sig_loc.at[:, idx, idx].add(d_loc)
        r = ix * lm + jnp.arange(lm)
        c = iy * ln + jnp.arange(ln)
        is_diag = r[:, None] == c[None, :]
        d_rows = jnp.take(diag_kn, r, axis=1).astype(sig_loc.dtype)
        return sig_loc + jnp.where(is_diag[None, :, :], d_rows[:, :, None],
                                   jnp.zeros((), sig_loc.dtype))

    return jax.jit(_add_local, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))


def _prepare_diag_head(diag, *, nk_tot: int, mesh_xy: Mesh):
    """Broadcast + place a 1-D ``(nb,)`` or 2-D ``(nk, nb)`` diagonal head on device."""
    arr = np.asarray(diag, dtype=np.complex128)
    if arr.ndim == 1:
        arr = np.broadcast_to(arr[None, :], (int(nk_tot), arr.shape[0]))
    arr = np.ascontiguousarray(arr)
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        arr = np.asarray(multihost_utils.broadcast_one_to_all(arr), dtype=np.complex128)
    from common.collectives import device_put_process_local
    return device_put_process_local(arr, NamedSharding(mesh_xy, P(None, None)))


def _wfns_has_psi_mun(wfns) -> bool:
    """True when ``wfns`` carries an explicit ``psi_mun`` face (2x layout)."""
    parent = getattr(wfns, "green_parent", None)
    return getattr(parent if parent is not None else wfns, "psi_mun", None) is not None


def _slice_green_faces_if_needed(wfns, eff_nb: int, nb_full: int, mesh_xy: Mesh):
    """Return ``(g_mun, g_nmu, proj_nmu, proj_mun, sliced)`` with Green faces trimmed to ``eff_nb``."""
    from .wavefunction_bundle import parent_sigma_operands
    g_mun, g_nmu, proj_nmu, proj_mun, _, _ = parent_sigma_operands(wfns)
    if eff_nb >= nb_full:
        return g_mun, g_nmu, proj_nmu, proj_mun, None
    in_layout = getattr(wfns, "layout", "face")
    if g_mun is g_nmu:
        g_sl = _slice_green_faces_program(
            mesh_xy, nb_full, eff_nb, input_layout=in_layout, single_face=True,
        )(g_nmu)
        return g_sl, g_sl, proj_nmu, proj_mun, (g_sl,)
    sliced = _slice_green_faces_program(
        mesh_xy, nb_full, eff_nb, input_layout=in_layout,
    )(g_mun, g_nmu)
    return sliced[0], sliced[1], proj_nmu, proj_mun, sliced


def _static_real_diag_device(sx, mesh_xy: Mesh):
    """Extract the replicated real ``(nk, nb)`` diagonal on device (1x host sync downstream)."""
    from .qsgw_utils import _extract_diag_sharded_kernel, _is_band_sharded_static
    if _is_band_sharded_static(sx):
        arr4 = jax.lax.with_sharding_constraint(
            jnp.expand_dims(sx, axis=0),
            NamedSharding(mesh_xy, P(None, None, "x", "y")),
        )
        return _extract_diag_sharded_kernel(mesh_xy)(arr4)[0].real
    return jnp.diagonal(sx, axis1=1, axis2=2).real


def _sweep_stored_tail_stores(stores, wedge, pairs, mesh_xy: Mesh, eval_store):
    """Group ``pairs`` by store, call ``eval_store(items, interaction)`` once per store, and release all."""
    from .v_source import VSource
    by_p: dict[int, list[tuple[int, int]]] = {}
    for out_i, (p_idx, m_idx) in enumerate(pairs):
        by_p.setdefault(int(p_idx), []).append((out_i, int(m_idx)))
    try:
        for p_idx, st in enumerate(stores):
            items = by_p.get(p_idx)
            if not items:
                st.release()
                continue
            raw = inter = None
            try:
                raw = st.raw if st.tier == "device" else VSource.of(st, mesh_xy=mesh_xy)
                inter = wedge.with_values(raw)
                eval_store(items, inter)
            finally:
                inter = None
                raw = None
                st.release()
    finally:
        for st in stores:
            st.release()


def _add_diag_head(sig, diag, *, nk_tot: int, mesh_xy: Mesh):
    """Broadcast + add a 1-D ``(nb,)`` or 2-D ``(nk, nb)`` diagonal head onto ``sig``."""
    from .qsgw_utils import _is_band_sharded_static
    diag_j = _prepare_diag_head(diag, nk_tot=nk_tot, mesh_xy=mesh_xy)
    return _add_diag_head_kernel(mesh_xy, _is_band_sharded_static(sig))(sig, diag_j)


def _add_static_head(sig_sx, sig_coh, *, static_head_terms, meta, mesh_xy,
                     do_screened: bool):
    """Add the q→0 head correction to SX/COH (no-op if terms is None)."""
    if static_head_terms is None:
        return sig_sx, sig_coh
    sx_diag = (static_head_terms.sigma_sx_diag if do_screened
               else static_head_terms.sigma_x_diag)
    sig_sx = _add_diag_head(sig_sx, sx_diag, nk_tot=meta.nk_tot, mesh_xy=mesh_xy)
    if do_screened:
        sig_coh = _add_diag_head(
            sig_coh, static_head_terms.sigma_coh_diag,
            nk_tot=meta.nk_tot, mesh_xy=mesh_xy)
    return sig_sx, sig_coh


# ---------------------------------------------------------------------------
# Top-level driver.
# ---------------------------------------------------------------------------

def compute_cohsex_sigma(
    wfns,
    V_q: jax.Array,
    W_q: jax.Array,
    meta,
    mesh_xy: Mesh,
    *,
    Gij: jax.Array | None = None,
    do_screened: bool = True,
    static_head_terms=None,
    compute_bare_x: bool = True,
    wfns_transverse=None,
    bispinor_v_q_path=None,
    mu_bases=None,
    occupation_state=None,
    _force_subtile_2d: tuple[int, int] | None = None,
) -> dict:
    """Evaluate static COHSEX self-energy components.

    Parameters
    ----------
    wfns, V_q, W_q
        Wavefunction bundle and flat-q Coulomb / screened operands
        (nq, μ, μ).  Pass V_q for W_q when ``do_screened=False`` (the
        caller is responsible for that substitution; the Gij-based
        sx/coh channels don't test it themselves).
    Gij
        Band-space occupation projector (nk, nb_sigma, nb_sigma).
        If ``None``, built via :func:`build_Gij`.  Kept as a parameter
        so the SC-COHSEX loop can iterate on it.
    static_head_terms
        Optional q→0 head correction terms.  Applied to SX/COH and
        separately to the bare-X pass.
    compute_bare_x
        Whether to also compute Σ_X (bare exchange) using V_q.
    occupation_state
        The iteration's :class:`gw.efermi.OccupationState`, or ``None``.
        ``None`` is the insulating default and keeps the integer ``occ >
        0.5`` projector bit-for-bit; a state makes Σ_X / Σ_SX / V_H read
        the same ``diag(f)`` weights Σ_c already uses.  Mutually
        exclusive with an explicit ``Gij`` (see :func:`_resolve_Gij`).

    Returns
    -------
    dict with keys:
        sig_sx   (nk, nb_sigma, nb_sigma)  physical occupied/SX component:
                                              screened charge exchange + head,
                                              plus bare transverse Σ^B when
                                              the bispinor operands are present
        sig_coh  (nk, nb_sigma, nb_sigma)  Coulomb hole + head (if screened)
        sig_x    (nk, nb_sigma, nb_sigma)  bare exchange + head, or None

    All returned arrays are pinned to **fully-replicated** sharding
    ``P(None, None, None)`` so the post-self-energy plumbing in
    ``gw_jax`` can operate on replicated H_kmn without resharding seams.
    They are small (``nk · nb_sigma² · 16 B`` ≲ tens of MB) so replication
    is essentially free; the heavy ω-grid Σ_c tensor stays sharded
    upstream in ``ppm_sigma`` and is only collapsed into a replicated
    Σ_xc^QSGW after the energy-domain contraction.
    """
    from ffi.fft import wait_prewarm_ready
    wait_prewarm_ready()
    kgrid = meta.kgrid
    nk_tot = int(meta.nk_tot)
    sigma_sx_k, sigma_coh_k = _make_cohsex_kernels(
        mesh_xy, kgrid, nk_tot, **_face_kwargs(wfns))
    fused = bool(getattr(sigma_sx_k, "_supports_fused_finalize", False))
    occ = _resolve_Gij(Gij, meta, mesh_xy, occupation_state, compact=True, host=fused)
    nb_sigma = wfns.slices.nb_sigma
    # Only share prepared full-band Green faces across SX/COH/X when BOTH W_q
    # and V_q are resident; when either is host-staged, host-streamed SX/X do
    # not use green_cache and must trim to the occupied band ceiling n_occ.
    any_host_interaction = _is_host_interaction(W_q) or _is_host_interaction(V_q)
    green_cache = {} if (fused and not any_host_interaction) else None
    try:
        if fused:
            sx_diag = (None if static_head_terms is None else
                       (static_head_terms.sigma_sx_diag if do_screened
                        else static_head_terms.sigma_x_diag))
            coh_diag = (None if (static_head_terms is None or not do_screened)
                        else static_head_terms.sigma_coh_diag)
            sig_sx = sigma_sx_k(
                wfns, occ, W_q, finalize_nb=nb_sigma, head_diag=sx_diag,
                green_cache=(None if _is_host_interaction(W_q) else green_cache),
                _force_subtile_2d=_force_subtile_2d,
                receipt_label="COHSEX",
            )
            sig_coh = sigma_coh_k(
                wfns, W_q, V_q, finalize_nb=nb_sigma, head_diag=coh_diag,
                green_cache=(None if any_host_interaction else green_cache),
                _force_subtile_2d=_force_subtile_2d,
                receipt_label="",
            )
        else:
            sig_sx  = sigma_sx_k(wfns, occ, W_q, receipt_label="COHSEX")
            sig_coh = sigma_coh_k(wfns, W_q, V_q, receipt_label="")
            sig_sx  = _finalize_band_sigma(sig_sx, nb_sigma, mesh_xy)
            sig_coh = _finalize_band_sigma(sig_coh, nb_sigma, mesh_xy)
            sig_sx, sig_coh = _add_static_head(
                sig_sx, sig_coh,
                static_head_terms=static_head_terms,
                meta=meta, mesh_xy=mesh_xy, do_screened=do_screened)
        from common.timing import stage_wait
        stage_wait(sig_sx, sig_coh)

        sig_x = None
        sig_x_b = None
        if compute_bare_x:
            if fused:
                x_diag = None if static_head_terms is None else static_head_terms.sigma_x_diag
                sig_x = sigma_sx_k(
                    wfns, occ, V_q, finalize_nb=nb_sigma, head_diag=x_diag,
                    green_cache=(None if _is_host_interaction(V_q) else green_cache),
                    _force_subtile_2d=_force_subtile_2d,
                    receipt_label="",
                )
            else:
                sig_x = sigma_sx_k(wfns, occ, V_q, receipt_label="")
                sig_x = _finalize_band_sigma(sig_x, nb_sigma, mesh_xy)
                if static_head_terms is not None:
                    sig_x = _add_diag_head(
                        sig_x, static_head_terms.sigma_x_diag,
                        nk_tot=meta.nk_tot, mesh_xy=mesh_xy)
            stage_wait(sig_x)   # a timing-only wait (LORRAX_STAGE_SYNC)
    finally:
        if green_cache is not None:
            green_cache.clear()

    if compute_bare_x:
        # Bispinor bare exchange: add Σ^B (transverse-only sum over
        # (i, j) ∈ {1, 2, 3}²) to the bare-X diagnostic AND to the
        # physical occupied/SX component.
        if wfns_transverse is not None and bispinor_v_q_path is not None:
            from .sigma_x_bispinor import compute_sigma_x_bispinor
            Gij_occ = Gij if Gij is not None else _build_occ_kn(meta, mesh_xy, occupation_state)
            sig_x_b = compute_sigma_x_bispinor(
                wfns_transverse=wfns_transverse,
                Gij=Gij_occ,
                bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
                meta=meta, mesh_xy=mesh_xy,
            )
            stage_wait(sig_x_b)
            sig_x = sig_x + sig_x_b
            sig_sx = sig_sx + sig_x_b

    return {
        "sig_sx":  sig_sx,
        "sig_coh": sig_coh,
        "sig_x":   sig_x,
        "sig_x_b": sig_x_b,
    }


def compute_sigma_x(
    wfns,
    V_q: jax.Array,
    meta,
    mesh_xy: Mesh,
    *,
    Gij: jax.Array | None = None,
    static_head_terms=None,
    head_diag=None,
    nb_out: int | None = None,
    wfns_transverse=None,
    bispinor_v_q_path=None,
    mu_bases=None,
    occupation_state=None,
    return_transverse: bool = False,
    receipt_label: str = "Sigma_x",
    _force_subtile_2d: tuple[int, int] | None = None,
):
    """Bare-exchange-only path for modes without static screening.

    Accepts ``V_q`` as either a resident ``jax.Array`` / ``QirrOperator`` or a
    host-staged ``QHostSpill`` (or ``QirrOperator(values=QHostSpill)``), automatically
    streaming 2D ``(μ_b, ν_c)`` sub-tiles without ever materializing full ``(Q, μ, μ)``.

    Parameters
    ----------
    nb_out : int or None, optional
        Output band count for ``Sigma_x (nk, nb_out, nb_out)``.  Defaults to
        ``wfns.slices.nb_sigma`` (exact historical behavior).  Callers such as
        the hybrid exact-exchange head velocity commutator pass the full head
        band extent (``<= wfns.slices.b4``).
    head_diag : array_like or None, optional
        Optional ``(nk, nb_out)`` or ``(nb_out,)`` diagonal ``q=0, G=0`` head
        contribution in Ry.  Overrides ``static_head_terms.sigma_x_diag`` when
        provided.
    """
    from ffi.fft import wait_prewarm_ready
    wait_prewarm_ready()
    nb_target = int(wfns.slices.nb_sigma) if nb_out is None else int(nb_out)
    fkw = _face_kwargs(wfns)
    if nb_out is not None:
        nb_face = int(fkw["face_shape"][1])
        if nb_target <= 0 or nb_target > nb_face:
            raise ValueError(
                f"compute_sigma_x: nb_out={nb_target} outside loaded band extent [1, {nb_face}]."
            )
        fkw["nb_window"] = nb_target
    sigma_sx_k, _ = _make_cohsex_kernels(
        mesh_xy, meta.kgrid, int(meta.nk_tot), **fkw)
    fused = bool(getattr(sigma_sx_k, "_supports_fused_finalize", False))
    occ = _resolve_Gij(Gij, meta, mesh_xy, occupation_state, compact=True, host=fused)
    x_diag = (
        head_diag
        if head_diag is not None
        else (None if static_head_terms is None else static_head_terms.sigma_x_diag)
    )
    from common.timing import stage_wait
    if fused:
        sig_x = sigma_sx_k(
            wfns, occ, V_q, finalize_nb=nb_target, head_diag=x_diag,
            _force_subtile_2d=_force_subtile_2d, receipt_label=receipt_label,
        )
        stage_wait(sig_x)   # a timing-only wait (LORRAX_STAGE_SYNC)
    else:
        sig_x = sigma_sx_k(wfns, occ, V_q, receipt_label=receipt_label)
        sig_x = _finalize_band_sigma(sig_x, nb_target, mesh_xy)
        stage_wait(sig_x)   # a timing-only wait (LORRAX_STAGE_SYNC)

        if x_diag is not None:
            sig_x = _add_diag_head(
                sig_x, x_diag,
                nk_tot=meta.nk_tot, mesh_xy=mesh_xy)
            stage_wait(sig_x)   # a timing-only wait (LORRAX_STAGE_SYNC)

    sig_x_b = None
    if wfns_transverse is not None and bispinor_v_q_path is not None:
        from .sigma_x_bispinor import compute_sigma_x_bispinor
        Gij_occ = Gij if Gij is not None else _build_occ_kn(meta, mesh_xy, occupation_state)
        sig_x_b = compute_sigma_x_bispinor(
            wfns_transverse=wfns_transverse,
            Gij=Gij_occ,
            bispinor_v_q_path=bispinor_v_q_path, mu_bases=mu_bases,
            meta=meta, mesh_xy=mesh_xy,
        )
        stage_wait(sig_x_b)
        sig_x = sig_x + sig_x_b

    if return_transverse:
        return sig_x, sig_x_b
    return sig_x


_CANONICAL_COMPUTE_SIGMA_X = compute_sigma_x


def compute_sigma_x_stored_tail(
    wfns,
    stores,
    wedge,
    weights_list,
    pairs,
    meta,
    mesh_xy: Mesh,
    *,
    nb_out: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
    room_bytes: int | None = None,
) -> list[np.ndarray]:
    """Batched bare-exchange diagonal evaluation for :func:`gw.band_tail_electrons._stored_part`.

    Shares ``prepare_green_operands`` (1x), builds each unique ``G_m`` once across ``p >= m``
    (4x instead of 10x on resident stores), sweeps host/disk stores once across all their ``m``
    weights (4x instead of 10x), releases every store in ``try/finally``, and syncs diagonals
    to host once.
    """
    from ffi.fft import wait_prewarm_ready
    from .qsgw_utils import static_sigma_diag_to_host

    wait_prewarm_ready()
    nb_sig = int(wfns.slices.nb_sigma)
    nb_target = nb_sig if nb_out is None else int(nb_out)
    fkw = _face_kwargs(wfns)
    if nb_target > nb_sig:
        nb_face = int(fkw["face_shape"][1])
        if nb_target > nb_face:
            raise ValueError(
                f"compute_sigma_x_stored_tail: nb_out={nb_target} outside loaded band extent [1, {nb_face}]."
            )
        fkw["nb_window"] = nb_target
    sigma_sx_k, _ = _make_cohsex_kernels(
        mesh_xy, meta.kgrid, int(meta.nk_tot), **fkw)
    stored_tail_fn = getattr(sigma_sx_k, "_stored_tail", None)
    if stored_tail_fn is not None:
        return stored_tail_fn(
            wfns, stores, wedge, weights_list, pairs,
            nb_out=nb_target, _force_subtile_2d=_force_subtile_2d,
            room_bytes=room_bytes,
        )
    # Full-k non-parent fallback (e.g. small synthetic fixtures without green_parent).
    out_diags: list[np.ndarray | None] = [None] * len(pairs)

    def _eval_fullk(items, inter):
        for out_i, m_idx in items:
            sx = compute_sigma_x(
                wfns, inter, meta, mesh_xy, Gij=weights_list[m_idx],
                nb_out=nb_target if nb_target > nb_sig else None,
                receipt_label="", _force_subtile_2d=_force_subtile_2d,
            )
            out_diags[out_i] = np.real(static_sigma_diag_to_host(sx, mesh_xy))[:, :nb_target]

    _sweep_stored_tail_stores(stores, wedge, pairs, mesh_xy, _eval_fullk)
    return [d for d in out_diags if d is not None]
