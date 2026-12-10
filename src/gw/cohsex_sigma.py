"""Contract static screened exchange and Coulomb hole on canonical parent wavefunctions."""
from __future__ import annotations

from ffi import _services
_services.ensure_on_path()
from distrib_la import mesh_key as _mesh_key
from functools import lru_cache, partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .greens_function_kernel import build_G
from .head_correction import static_head_terms_to_kij
from .wavefunction_bundle import project as _project
from .wavefunction_bundle import (SIGMA_CONV_G7D_SPEC, V_FFT5D_SPEC,
                                  sigma_conv_operand)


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
    """``(nk, nb_sigma)`` weights or ``(nk, nb_sigma, nb_sigma)`` diagonal matrix
    -> ``(nk, nb_full)`` weight vector zero-padded beyond ``nb_sigma``."""
    if nb_sigma > nb_full:
        raise ValueError(
            f"_occ_diag_full: nb_sigma={nb_sigma} exceeds nb_full={nb_full}")
    diag = Gij if Gij.ndim == 2 else jnp.diagonal(Gij, axis1=1, axis2=2)
    return jnp.pad(diag, ((0, 0), (0, nb_full - nb_sigma)))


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


def screened_minus_bare(W_q, V_q, *, consume_w: bool = False):
    """``W - V`` on W's wedge: V (a full-zone array or an operator on the same
    wedge) is read at the wedge rows, where its unfold is the identity.

    ``consume_w=True`` donates ``W_q``'s buffer in place when it does not alias
    ``V_q``; callers must not read ``W_q`` afterward (``V_q`` stays borrowed).
    """
    W = interaction_operator(W_q)
    V = interaction_operator(V_q).restrict(W)
    donate = bool(consume_w) and (W.values is not V.values)
    return W.with_values(_subtract_interaction_program(donate)(W.values, V.values))


def _hole_interaction(W_q, V_q, *, consume_w: bool = False):
    """The Coulomb hole's interaction: ``W - V``, or ``W`` itself when ``V_q`` is None
    (GN-PPM's invalid-pole static limit, whose ``W^c(0)`` is already ``W - V``)."""
    return W_q if V_q is None else screened_minus_bare(W_q, V_q, consume_w=consume_w)


def interaction_operator(interaction):
    """``interaction`` as a ``QirrOperator``: a full-zone array is its own trivial wedge."""
    from symmetry_maps import QirrOperator
    return QirrOperator.of(interaction)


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

    _windowed_pair = (
        None if window is None else jax.jit(
            lambda psi_left, psi_right: (
                pad_to_axis(psi_left, window, axis=1),
                pad_to_axis(psi_right, window, axis=3),
            )
        )
    )

    def _window_noop(psi_left, psi_right) -> bool:
        return (window is None
                or (int(window.logical) == int(window.carrier)
                    and int(psi_left.shape[1]) == int(window.carrier)
                    and int(psi_right.shape[3]) == int(window.carrier)))

    def _windowed(psi_left, psi_right):
        """The projection endpoints cut to the output window (bands on axes 1 and 3)."""
        if _window_noop(psi_left, psi_right):
            return psi_left, psi_right
        return (pad_to_axis(psi_left, window, axis=1),
                pad_to_axis(psi_right, window, axis=3))

    def _windowed_eager(psi_left, psi_right):
        if _window_noop(psi_left, psi_right):
            return psi_left, psi_right
        return _windowed_pair(psi_left, psi_right)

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
        from common.collectives import (device_put_process_local,
                                        device_put_process_local_cached)
        from symmetry_maps import unfold_file_wedge_band_operator
        from .ppm_tau_kernel import _get_sigma_kij_kernel, sigma_kconv_tables
        _sym = k_unfold_plan.sym
        _face_shape = tuple(int(v) for v in face_shape)
        _rep_sh = NamedSharding(mesh_xy, P())
        _nk_full = int(_sym.nk_tot)

        static_nodes = {}
        static_compiled = {}

        def _parent_sigma(wfns, weights, interaction, prefactor, g_load, *,
                          finalize_nb=None, head_diag=None, green_cache=None,
                          sum_layout=None, nb_sum=None):
            """One admitted static node, sharing the dynamic sum-band layout chooser."""
            from .wavefunction_bundle import parent_sigma_operands
            from .ppm_tau_kernel import sigma_pass_price
            from .subtile_stream import prepare_green_operands
            nb_fin = None if finalize_nb is None else int(finalize_nb)
            eff_nb = nb_full if nb_sum is None else int(nb_sum)
            eff_face_shape = (_face_shape[0], eff_nb, _face_shape[2], _face_shape[3])
            pref_dev = device_put_process_local_cached(np.float64(prefactor), _rep_sh)
            if nb_fin is None:
                diag_dev = device_put_process_local_cached(np.empty((0, 0), np.complex128), _rep_sh)
            elif head_diag is None:
                diag_dev = device_put_process_local_cached(
                    np.zeros((_nk_full, nb_fin), np.complex128),
                    NamedSharding(mesh_xy, P(None, None)))
            else:
                diag_dev = _prepare_diag_head(head_diag, nk_tot=_nk_full, mesh_xy=mesh_xy)

            def build(chosen_sum_layout, prepared):
                key = (chosen_sum_layout, interaction.wedge_key(), nb_fin, eff_nb)
                if key not in static_nodes:
                    kernel = _get_sigma_kij_kernel(
                        mesh_xy=mesh_xy, kgrid=kgrid, layout=layout,
                        face_shape=eff_face_shape,
                        face_band_extent=(nb_full if band_extent is None else band_extent),
                        k_unfold_plan=k_unfold_plan, q_wedge=interaction, static=True,
                        sum_layout=chosen_sum_layout)
                    from distrib_la import cuda_lhs_jit
                    _static_jit = (partial(cuda_lhs_jit, mesh_xy)
                                   if chosen_sum_layout == "face" else jax.jit)
                    if nb_fin is None:
                        @_static_jit
                        def node(operands, weights, interaction, g_load, pref, _diag):
                            zero = jnp.zeros((), jnp.float64)
                            parent_rows = kernel(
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
                            parent_rows = kernel(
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
                ckey = (node, jax.tree.structure(args),
                        tuple((tuple(x.shape), str(x.dtype), getattr(x, "format", x.sharding))
                              for x in jax.tree.leaves(args)))
                compiled = static_compiled.get(ckey)
                if compiled is None:
                    compiled = static_compiled[ckey] = node.lower(*args).compile()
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

            g_mun, g_nmu, proj_nmu, proj_mun, _, _ = parent_sigma_operands(wfns)
            sliced = None
            if eff_nb < nb_full:
                sliced = _slice_green_faces_program(mesh_xy, nb_full, eff_nb)(g_mun, g_nmu)
                g_mun, g_nmu = sliced
            try:
                faces = (g_mun, g_nmu, *_windowed_eager(proj_nmu, proj_mun))
                chosen_layout, prepared, compiled = prepare_green_operands(
                    faces, mesh_xy, build, label="Sigma", _force_layout=sum_layout)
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
            nb_sig = int(wfns.slices.nb_sigma)
            if nb_sig > nb_full:
                raise ValueError(
                    f"_occ_diag_full: nb_sigma={nb_sig} exceeds nb_full={nb_full}")
            g_np = np.asarray(jax.device_get(Gij) if isinstance(Gij, jax.Array) else Gij)
            diag = g_np if g_np.ndim == 2 else np.diagonal(g_np, axis1=1, axis2=2)
            pad_w = (np.pad(diag, ((0, 0), (0, nb_full - nb_sig)))
                     if nb_full > nb_sig else np.ascontiguousarray(diag))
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
                      green_cache=None, sum_layout=None):
            W, g_load = _with_tables(interaction_operator(W_q))
            parent_w = _occupied_weights_host(wfns, Gij)
            nb_sum = None
            if green_cache is None:
                nb_cand = _active_band_ceiling(parent_w, nb_full, mesh_xy)
                if nb_cand < nb_full:
                    nb_sum = nb_cand
                    parent_w = np.ascontiguousarray(parent_w[:, :nb_sum])
            weights = device_put_process_local(parent_w, _rep_sh)
            return _parent_sigma(wfns, weights, W, 1.0, g_load,
                                 finalize_nb=finalize_nb, head_diag=head_diag,
                                 green_cache=green_cache, sum_layout=sum_layout,
                                 nb_sum=nb_sum)

        def warmed_coh(wfns, W_q, V_q, *, ri_bands=None, finalize_nb=None, head_diag=None,
                       green_cache=None, consume_w: bool = False, sum_layout=None):
            W, g_load = _with_tables(interaction_operator(W_q))
            return _parent_sigma(wfns, coh_weights(wfns, ri_bands=ri_bands),
                                 _hole_interaction(W, V_q, consume_w=consume_w), -0.5, g_load,
                                 finalize_nb=finalize_nb, head_diag=head_diag,
                                 green_cache=green_cache, sum_layout=sum_layout)

        warmed_sx._supports_fused_finalize = True
        warmed_coh._supports_fused_finalize = True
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

    from common.collectives import device_put_process_local_cached
    _rep_sh = NamedSharding(mesh_xy, P())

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
    def warmed_sx(wfns, Gij, W_q, *, green_cache=None, sum_layout=None):
        del green_cache, sum_layout
        return sigma_sx(wfns, Gij, _convolve.warmed(W_q))

    def warmed_coh(wfns, W_q, V_q, *, ri_bands=None, green_cache=None,
                   consume_w: bool = False, sum_layout=None):
        del green_cache, consume_w, sum_layout
        s = wfns.slices
        bands = (s.sigma_sum if ri_bands is None
                 else slice(int(ri_bands[0]), int(ri_bands[1])))
        nb_e = int(wfns.enk.shape[1])
        lo_i = max(0, min(nb_e, int(bands.start or 0)))
        hi_i = max(lo_i, min(nb_e, nb_e if bands.stop is None else int(bands.stop)))
        lo = device_put_process_local_cached(np.int32(lo_i), _rep_sh)
        hi = device_put_process_local_cached(np.int32(hi_i), _rep_sh)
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


@lru_cache(maxsize=32)
def _slice_green_faces_program(mesh_xy: Mesh, nb_full: int, nb_sum: int):
    """Slice ``(g_mun, g_nmu)`` to the leading ``nb_sum`` bands without gathering ``nb_full``.

    ``g_mun`` is ``(n_par, ns, mu, nb_full)`` at ``P(None, None, 'x', 'y')`` and
    ``g_nmu`` is ``(n_par, nb_full, ns, mu)`` at ``P(None, 'x', None, 'y')``.
    Each rank emits only bands in ``[0, nb_sum)`` and scatters with native
    ``jax.lax.psum_scatter`` (exact: every global band has a unique owner).
    """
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
            iy = jax.lax.axis_index("y")
            g_y = jnp.arange(nb_sum, dtype=jnp.int32).reshape(py, dst_y)
            lo_y = iy * src_y
            mine_y = (g_y >= lo_y) & (g_y < lo_y + src_y)
            idx_y = jnp.where(mine_y, g_y - lo_y, jnp.int32(0))
            contrib_y = jnp.where(
                mine_y[None, None, None, :, :],
                jnp.take(g_mun_loc, idx_y, axis=3),
                jnp.zeros((), g_mun_loc.dtype),
            )
            mun_out = jax.lax.psum_scatter(
                contrib_y, "y", scatter_dimension=3, tiled=False
            )

        if px == 1:
            nmu_out = g_nmu_loc[:, :nb_sum, :, :]
        else:
            ix = jax.lax.axis_index("x")
            g_x = jnp.arange(nb_sum, dtype=jnp.int32).reshape(px, dst_x)
            lo_x = ix * src_x
            mine_x = (g_x >= lo_x) & (g_x < lo_x + src_x)
            idx_x = jnp.where(mine_x, g_x - lo_x, jnp.int32(0))
            contrib_x = jnp.where(
                mine_x[None, :, :, None, None],
                jnp.take(g_nmu_loc, idx_x, axis=1),
                jnp.zeros((), g_nmu_loc.dtype),
            )
            nmu_out = jax.lax.psum_scatter(
                contrib_x, "x", scatter_dimension=1, tiled=False
            )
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


def _add_diag_head(sig, diag, *, nk_tot: int, mesh_xy: Mesh):
    """Broadcast + add a 1-D ``(nb,)`` or 2-D ``(nk, nb)`` diagonal head onto ``sig``."""
    diag_j = _prepare_diag_head(diag, nk_tot=nk_tot, mesh_xy=mesh_xy)
    spec = getattr(getattr(sig, "sharding", None), "spec", None)
    sharded = (spec is not None and len(tuple(spec)) >= 3
               and (tuple(spec)[1] is not None or tuple(spec)[2] is not None))
    return _add_diag_head_kernel(mesh_xy, sharded)(sig, diag_j)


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
    kgrid = meta.kgrid
    nk_tot = int(meta.nk_tot)
    sigma_sx_k, sigma_coh_k = _make_cohsex_kernels(
        mesh_xy, kgrid, nk_tot, **_face_kwargs(wfns))
    fused = bool(getattr(sigma_sx_k, "_supports_fused_finalize", False))
    occ = _resolve_Gij(Gij, meta, mesh_xy, occupation_state, compact=True, host=fused)
    nb_sigma = wfns.slices.nb_sigma
    green_cache = {} if fused else None
    try:
        if fused:
            sx_diag = (None if static_head_terms is None else
                       (static_head_terms.sigma_sx_diag if do_screened
                        else static_head_terms.sigma_x_diag))
            coh_diag = (None if (static_head_terms is None or not do_screened)
                        else static_head_terms.sigma_coh_diag)
            sig_sx = sigma_sx_k(wfns, occ, W_q, finalize_nb=nb_sigma, head_diag=sx_diag,
                                green_cache=green_cache)
            sig_coh = sigma_coh_k(wfns, W_q, V_q, finalize_nb=nb_sigma, head_diag=coh_diag,
                                  green_cache=green_cache)
        else:
            sig_sx  = sigma_sx_k(wfns, occ, W_q)
            sig_coh = sigma_coh_k(wfns, W_q, V_q)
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
                sig_x = sigma_sx_k(wfns, occ, V_q, finalize_nb=nb_sigma, head_diag=x_diag,
                                   green_cache=green_cache)
            else:
                sig_x = sigma_sx_k(wfns, occ, V_q)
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
    wfns_transverse=None,
    bispinor_v_q_path=None,
    mu_bases=None,
    occupation_state=None,
    return_transverse: bool = False,
):
    """Bare-exchange-only path for modes without static screening.

    Skips the screened SX/COH kernels entirely — used by callers that
    don't need them (X_ONLY mode, and PPM modes via the dispatcher,
    which gets its dynamic Σ_c straight from
    :mod:`gw.ppm_pipeline`).  Each kernel is the same jit'd primitive
    used by :func:`compute_cohsex_sigma`, just called from a Python
    entry that won't ever invoke ``sigma_sx_k(W_q)`` or
    ``sigma_coh_k(W_q, V_q)`` and so saves two flat-q convolutions per
    call (≈ the ``W_q`` cost on each, roughly half the cohsex_sigma
    wall on dense band manifolds).

    Bispinor: identical to ``compute_cohsex_sigma``'s ``compute_bare_x``
    branch — Σ^B is added to ``sig_x`` when both ``wfns_transverse``
    and ``bispinor_v_q_path`` are supplied.

    ``occupation_state`` carries the same contract as in
    :func:`compute_cohsex_sigma`: ``None`` is insulating and bit-exact,
    a state puts ``diag(f)`` into Σ_X.
    """
    sigma_sx_k, _ = _make_cohsex_kernels(
        mesh_xy, meta.kgrid, int(meta.nk_tot), **_face_kwargs(wfns))
    fused = bool(getattr(sigma_sx_k, "_supports_fused_finalize", False))
    occ = _resolve_Gij(Gij, meta, mesh_xy, occupation_state, compact=True, host=fused)
    nb_sigma = wfns.slices.nb_sigma
    from common.timing import stage_wait
    if fused:
        x_diag = None if static_head_terms is None else static_head_terms.sigma_x_diag
        sig_x = sigma_sx_k(wfns, occ, V_q, finalize_nb=nb_sigma, head_diag=x_diag)
        stage_wait(sig_x)   # a timing-only wait (LORRAX_STAGE_SYNC)
    else:
        sig_x = sigma_sx_k(wfns, occ, V_q)
        sig_x = _finalize_band_sigma(sig_x, nb_sigma, mesh_xy)
        stage_wait(sig_x)   # a timing-only wait (LORRAX_STAGE_SYNC)

        if static_head_terms is not None:
            sig_x = _add_diag_head(
                sig_x, static_head_terms.sigma_x_diag,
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
