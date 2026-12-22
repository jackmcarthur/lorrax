"""The TD-aGW interaction model: ΔΣ_k[δρ] on the ISDF basis.

``build_td_agw_apply(mesh_xy, model)`` returns ``apply(drho) -> dsigma``,

    ΔΣ_{k,nm} = Σ_{k'n'm'} (K^H − K^W)_{knm,k'n'm'} δρ_{k',n'm'}        (Ry)

with K^W the screened direct term of the TDA BSE matvec
(``bse_stack_matvec.make_w_term``) on both orbital legs = the TD band window,
and K^H the Hartree term through the restart's head-less bare Coulomb matrix
``V_bar = V_qmunu[q=0]`` (G = 0 excluded for both Bulk3D and Slab2D;
``docs/theory/td_agw.md``), evaluated factorized directly on ``psi_X`` and
``psi_Y`` with neither hoisted ``M`` nor ``zeta_q.h5``.

The model bundle
----------------
A plain dict, the same whatever produced it (a GW restart, a densified BSE
bundle, a synthetic test).  ``assemble_td_model`` is its one constructor.

``psi_X``  (nk, nb_pad, ns, nmu_pad) c128, ``P(None,None,None,'x')`` —
           ψ_{nk,s}(r_μ) of the window, k in flat C order of ``kgrid``.
``psi_Y``  the same values at ``P(None,None,None,'y')``.
``W_R``    (nmu_pad, nmu_pad, nkx, nky, nkz) c128, ``P('x','y',None,None,None)``
           — static W(q) with its q = 0 head, inverse-FFT'd to R
           (``bse_gmres.ensure_W_R``), Ry.
``V_bar``  (nmu_pad, nmu_pad) c128, ``P('x','y')`` — head-less bare Coulomb
           matrix ``V_qmunu[q=0]`` (Ry), zero on pad slots.
``kgrid``, ``nspinor``, ``n_bands`` (logical window), ``band_lo`` (absolute
0-based first band), ``n_rmu`` (logical centroids), ``k_frac`` (nk, 3) — the
k of each row as sampled, ``receipts`` — provenance and checks.

The state ``drho`` / ``dsigma`` is (b, nk, nb_pad, nb_pad) c128 at
``P(None,None,'x','y')``: b density matrices (trials), k whole, row band on
'x', column band on 'y'.  Pad rows and columns are inert (ψ = 0 there).

Per-rank memory (P ranks, √P × √P mesh; see the theory page's cost table):
``16·[2·nk·nb·ns·Nμ/√P + (nk + 1)·Nμ²/P + b·nk·nb²]`` B,
plus ``16·nk·ns²·Nμ²/P`` for one trial's T on the routes that store it.
"""
from __future__ import annotations

import functools
import math
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax import shard_map as _shard_map_fn
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from lxkit import mark_varying, ordered_psum, ordered_psum_scatter

from bse.bse_preconditioner import exchange_spin_weight
from bse.bse_ring_comm import make_bse_shardings
from bse.bse_stack_matvec import make_w_term
from runtime.padding import pad_axis, padded_mu_extent

__all__ = [
    "TD_STATE_SPEC", "V_BAR_SPEC", "assemble_td_model", "build_td_agw_apply",
    "dense_td_kernel", "flat_k_rows", "load_td_model", "pad_td_state",
    "sample_window_psi", "strip_td_state", "td_state_sharding",
]

#: (b, k, n, m): trials and k whole, row band on 'x', column band on 'y'.
TD_STATE_SPEC = P(None, None, "x", "y")
#: Head-less bare Coulomb matrix V̄_μν = V_qmunu[q=0] on the 2D mesh.
V_BAR_SPEC = P("x", "y")
#: Deprecated sharding aliases retained for legacy synthetic gate scripts only.
ZETA_G_SPEC = P(None, ("x", "y"))
V_G_SPEC = P(("x", "y"))


@functools.lru_cache(maxsize=64)
def _reshard_kernel(out_sharding):
    """Cached reshard identity kernel keyed by ``NamedSharding``."""
    @functools.partial(jax.jit, out_shardings=out_sharding)
    def _copy(a):
        return a

    return _copy


@functools.lru_cache(maxsize=32)
def _v_bar_from_zeta_kernel(out_sharding):
    """Cached ``V_bar = zeta^H diag(v_G) zeta`` kernel keyed by ``NamedSharding``."""
    @functools.partial(jax.jit, out_shardings=out_sharding)
    def _v_bar(z, v):
        return jnp.einsum("uG,G,vG->uv", jnp.conj(z), v, z)

    return _v_bar


@functools.lru_cache(maxsize=64)
def _slice_pad_band_kernel(n_bands: int, mult: int, out_sharding):
    """Cached band slice + pad kernel keyed by ``(n_bands, mult, out_sharding)``."""
    nb = int(n_bands)
    m = int(mult)

    @functools.partial(jax.jit, out_shardings=out_sharding)
    def _slice_pad(a):
        return pad_axis(a[:, :nb], m, axis=1).array

    return _slice_pad


@functools.lru_cache(maxsize=64)
def _concat_vc_band_kernel(n_val: int, n_cond: int, out_sharding):
    """Cached valence/conduction concatenation kernel keyed by static extents."""
    nv, nc = int(n_val), int(n_cond)

    @functools.partial(jax.jit, out_shardings=out_sharding)
    def _concat(v, c):
        return jnp.concatenate([v[:, :nv], c[:, :nc]], axis=1)

    return _concat


#: Why each gate refuses: one reason per gate name, read by :func:`_refuse`.
_WHY = {
    "td_model_terms": "an operator with neither term is identically zero",
    "td_model_k_axis": "the W term reshapes the flat k axis onto the grid, so a partial k list "
                       "pairs the wrong k - k'",
    "td_model_mu_axis": "every centroid-indexed operand must share one padded extent, or the "
                        "mesh shards misalign their rows",
    "td_model_w_grid": "the k-convolution pairs each psi row with the W_R cell of the same grid",
    "td_k_on_grid": "the W convolution needs k on the unshifted grid, and a nearest-k fallback "
                    "would mislabel rows",
    "td_k_full_grid": "the k-convolution's FFT needs every grid point exactly once",
    "td_wfn_full_grid": "psi is sampled at every grid k, and an IBZ WFN would need an unfolding "
                        "this path does not do",
    "td_band_origin": "bands are absolute indices, and a stored window that starts elsewhere "
                      "would offset psi against W",
    "td_window_gap": "rho_eq = diag(f) needs occupied and empty bands in the window",
    "td_window_resolved": "the loader moved a window edge to close a degenerate multiplet, so "
                          "psi would not be the requested bands",
    "td_wfn_densified": "the densified psi come from the htransform, and TDGW's coarse WFN is "
                        "another basis",
    "td_centroids_md5": "psi sampled at other centroids does not match the restart's W and V_bar",
    "td_wfn_geometry": "psi(r_mu) from another FFT grid or cell falls on other points than the "
                       "restart's centroids",
    "td_velocity_full_window": "a full-window velocity is read from a velocity file",
    "td_velocity_loader": "this loader cannot carry the velocity, and dropping the request would "
                          "return no dipoles",
    "td_velocity_route": "the loader reads the velocity on the densified route only, so elsewhere "
                         "the request would be ignored",
    "td_velocity_full_window_loader": "this loader returns the window's cv dipoles only, so the "
                                      "vv' and cc' pairs would be missing",
    "td_velocity_position_fix": "the exact-position fix acts on the velocity the loader carries "
                                "through the htransform (the densified route), so elsewhere the "
                                "request would be ignored",
    "td_eqp_n_occ": "psi hold the DFT window, and a QP spectrum with another n_occ changes which "
                    "bands are occupied",
    "td_coulomb_policy": "the restart's Coulomb policy stamp records the system dimensionality "
                         "(sys_dim) needed by provenance and kernel export",
}


def _refuse(gate: str, got, want, fix: str):
    raise ValueError(f"GATE {gate}: got: {got}; want: {want}; why: {_WHY[gate]}; fix: {fix} "
                     f"(docs/theory/td_agw.md)")


def td_state_sharding(mesh_xy: Mesh) -> NamedSharding:
    """The ``(b, k, n, m)`` density-matrix sharding, ``P(None,None,'x','y')``."""
    return NamedSharding(mesh_xy, TD_STATE_SPEC)


# ===========================================================================
# The operator
# ===========================================================================

_HARTREE_TILE_BYTES = 128 << 20


def _hartree_tile_width(extent: int, per_elem_bytes: int, tile_bytes: int) -> int:
    """Tile width along a local centroid axis so transient contraction stays <= ``tile_bytes``."""
    b = max(1, min(int(extent), max(1, int(tile_bytes)) // max(1, int(per_elem_bytes))))
    if b < int(extent) and b >= 8:
        b = (b // 8) * 8
    return b


def _hartree_encode_local(X_m, psi_Y, psi_n_Y, out_dtype, *, tile_bytes: int | None = None):
    """Rank-local factorized Hartree encode ``S_part_y[b, nu_loc]`` without materializing ``M``.

    Computes ``S_part_y[b, nu] = Σ_{k, n_loc, m, s} ψ_{k,n,s}(ν) ψ*_{k,m,s}(ν) X[b,n,m,k]``
    with ``nu_loc`` tiled so transients stay bounded by ``tile_bytes``.
    """
    b = int(X_m.shape[0])
    n_loc = int(X_m.shape[1])
    nk = int(X_m.shape[3])
    ns = int(psi_Y.shape[2])
    nu_loc = int(psi_Y.shape[3])
    elem_bytes = int(jnp.dtype(out_dtype).itemsize)
    cap = int(_HARTREE_TILE_BYTES if tile_bytes is None else tile_bytes)
    bn = _hartree_tile_width(nu_loc, elem_bytes * b * nk * ns * n_loc, cap)
    if bn >= nu_loc:
        T = jnp.einsum("bnmk,kmsN->bksnN", X_m, jnp.conj(psi_Y))
        return jnp.einsum("bksnN,knsN->bN", T, psi_n_Y).astype(out_dtype)

    n_nu_blk = (nu_loc + bn - 1) // bn

    def _enc_step(S_acc, blk_idx):
        n0 = jnp.minimum(blk_idx * jnp.int32(bn), jnp.int32(nu_loc - bn))
        pm_blk = lax.dynamic_slice_in_dim(psi_Y, n0, bn, axis=3)
        pn_blk = lax.dynamic_slice_in_dim(psi_n_Y, n0, bn, axis=3)
        T_blk = jnp.einsum("bnmk,kmsN->bksnN", X_m, jnp.conj(pm_blk))
        S_blk = jnp.einsum("bksnN,knsN->bN", T_blk, pn_blk).astype(out_dtype)
        return lax.dynamic_update_slice_in_dim(S_acc, S_blk, n0, axis=1), None

    S_init = mark_varying(jnp.zeros((b, nu_loc), dtype=out_dtype), ("x", "y"))
    S_part_y, _ = lax.scan(_enc_step, S_init, jnp.arange(n_nu_blk, dtype=jnp.int32), unroll=1)
    return S_part_y


def _hartree_decode_local(U_x, psi_X, psi_m_X, out_dtype, *, tile_bytes: int | None = None):
    """Rank-local factorized Hartree decode ``out_part[b, n_full, m_loc, nk]`` without ``M``.

    Computes ``out_part[b, n, m_loc, k] = Σ_{mu_loc, s} ψ*_{k,n,s}(μ) ψ_{k,m,s}(μ) U[b,μ]``
    with ``mu_loc`` tiled so transients stay bounded by ``tile_bytes``.
    """
    b = int(U_x.shape[0])
    nk = int(psi_X.shape[0])
    n_full = int(psi_X.shape[1])
    ns = int(psi_X.shape[2])
    mu_loc = int(psi_X.shape[3])
    m_loc = int(psi_m_X.shape[1])
    elem_bytes = int(jnp.dtype(out_dtype).itemsize)
    cap = int(_HARTREE_TILE_BYTES if tile_bytes is None else tile_bytes)
    bm = _hartree_tile_width(mu_loc, elem_bytes * b * nk * m_loc * ns, cap)
    if bm >= mu_loc:
        W_m = jnp.einsum("bM,kmsM->bkmsM", U_x, psi_m_X)
        return jnp.einsum("knsM,bkmsM->bnmk", jnp.conj(psi_X), W_m).astype(out_dtype)

    n_mu_blk = (mu_loc + bm - 1) // bm
    exact_mu = (mu_loc % bm == 0)

    def _dec_step(out_acc, blk_idx):
        m0 = jnp.minimum(blk_idx * jnp.int32(bm), jnp.int32(mu_loc - bm))
        u_blk = lax.dynamic_slice_in_dim(U_x, m0, bm, axis=1)
        if not exact_mu:
            keep = jnp.arange(bm, dtype=jnp.int32) >= (blk_idx * jnp.int32(bm) - m0)
            u_blk = jnp.where(keep[None, :], u_blk, jnp.zeros((), dtype=u_blk.dtype))
        pn_blk = lax.dynamic_slice_in_dim(psi_X, m0, bm, axis=3)
        pm_blk = lax.dynamic_slice_in_dim(psi_m_X, m0, bm, axis=3)
        W_m = jnp.einsum("bM,kmsM->bkmsM", u_blk, pm_blk)
        blk = jnp.einsum("knsM,bkmsM->bnmk", jnp.conj(pn_blk), W_m).astype(out_dtype)
        return out_acc + blk, None

    out_init = mark_varying(jnp.zeros((b, n_full, m_loc, nk), dtype=out_dtype), ("x", "y"))
    out_part, _ = lax.scan(_dec_step, out_init, jnp.arange(n_mu_blk, dtype=jnp.int32), unroll=1)
    return out_part


def _make_hartree_term(mesh_xy: Mesh):
    """Factorized Hartree term through ``V_bar = V_qmunu[q=0]``, one ``shard_map`` over ('x','y').

    ``h(X, psi_X, psi_Y, V_bar, enc, dec) -> (w_s/N_k) Σ_{μ,ν} M[k,n,m,μ] V_bar[μ,ν] (Σ M* X)``
    with ``M[k,n,m,μ] = Σ_s ψ*_{nk,s}(μ) ψ_{mk,s}(μ)`` evaluated factorized directly
    from ``psi_X`` (``P(None,None,None,'x')``) and ``psi_Y`` (``P(None,None,None,'y')``),
    never materializing ``M`` and never reading ``zeta_q.h5``.

    ``X`` is ``(b, n_loc, m_loc, nk)`` at ``P(None,'x','y',None)``, ``V_bar`` is
    ``(mu_loc, nu_loc)`` at ``P('x','y')``; ``enc`` carries ``w_s/√N_k`` and ``dec``
    ``1/√N_k``.
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    xspec = P(None, "x", "y", None)
    psi_x = P(None, None, None, "x")
    psi_y = P(None, None, None, "y")

    def _h(X, psi_X, psi_Y, V_bar, enc, dec):
        out_dtype = jnp.result_type(X.dtype, psi_X.dtype, psi_Y.dtype, V_bar.dtype)
        n_loc = int(X.shape[1])
        m_loc = int(X.shape[2])

        # Encode on 'y': gather X along 'y' via leading axis 0 (Rule 5.2B).
        X_m = (
            jnp.moveaxis(lax.all_gather(jnp.moveaxis(X, 2, 0), "y", axis=0, tiled=True), 0, 2)
            if py > 1 else X
        )
        psi_n_Y = (
            lax.dynamic_slice_in_dim(psi_Y, lax.axis_index("x") * jnp.int32(n_loc), n_loc, axis=1)
            if px > 1 else psi_Y
        )
        S_part_y = _hartree_encode_local(X_m, psi_Y, psi_n_Y, out_dtype)
        S_y = (ordered_psum(S_part_y, "x") if px > 1 else S_part_y) * enc

        # Middle: U_x[b, mu_x] = Σ_nu V_bar[mu_x, nu_y] S_y[b, nu_y]
        U_part = jnp.einsum("MN,bN->bM", V_bar, S_y)
        U_x = ordered_psum(U_part, "y") if py > 1 else U_part

        # Decode on 'x': reduce over mu_x while scattering n across 'x'.
        psi_m_X = (
            lax.dynamic_slice_in_dim(psi_X, lax.axis_index("y") * jnp.int32(m_loc), m_loc, axis=1)
            if py > 1 else psi_X
        )
        out_part = _hartree_decode_local(U_x, psi_X, psi_m_X, out_dtype)
        out = ordered_psum_scatter(out_part, "x", scatter_dimension=1, tiled=True) if px > 1 else out_part
        return out * dec

    return _shard_map_fn(
        _h, mesh=mesh_xy,
        in_specs=(xspec, psi_x, psi_y, V_BAR_SPEC, P(), P()),
        out_specs=xspec, check_vma=False)


@functools.lru_cache(maxsize=None)
def _td_program(mesh_xy: Mesh, kgrid: tuple, nspinor: int, sex: bool, hartree: bool,
                backend: str):
    """The jitted ``(drho, psi_X, psi_Y, W_R, V_bar) -> dsigma``, one per static signature.

    ``backend`` is the k-convolution router's choice when the program is
    built (``ffi.fft.kconv_backend``): it is part of the key so a program
    built inside ``ffi.fft.xla_reference()`` is never served outside it.
    """
    if not (sex or hartree):
        _refuse("td_model_terms", "sex=False, hartree=False", "at least one term",
                "request the SEX term, the Hartree term or both")
    nkx, nky, nkz = (int(n) for n in kgrid)
    nk = nkx * nky * nkz
    sh = make_bse_shardings(mesh_xy)
    st = td_state_sharding(mesh_xy)
    w_term = make_w_term(mesh_xy, nkx, nky, nkz) if sex else None
    h_term = _make_hartree_term(mesh_xy) if hartree else None
    w_s = exchange_spin_weight(nspinor, "singlet")

    def _apply(drho, psi_X, psi_Y, W_R, V_bar):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=drho.real.dtype))
        X = lax.with_sharding_constraint(jnp.moveaxis(drho, 1, -1), sh.X)   # (b, n, m, k)
        out = jnp.zeros_like(X)
        if hartree:
            out = out + h_term(X, psi_X, psi_Y, V_bar, w_s / sqrt_nk, 1.0 / sqrt_nk)
        if sex:
            out = out - w_term(X, psi_X, psi_Y, W_R)
        return jnp.moveaxis(out, -1, 1)

    return jax.jit(_apply,
                   in_shardings=(st, sh.psi_x, sh.psi_y, sh.W, sh.V),
                   out_shardings=st)


def build_td_agw_apply(mesh_xy: Mesh, model: dict, *, sex: bool = True,
                       hartree: bool = True):
    """``apply(drho) -> dsigma``: the TD-aGW self-energy update on ``model``.

    Computes ΔΣ_{k,nm} = Σ_{k'n'm'} (s_H K^H − s_W K^W)_{knm,k'n'm'} δρ_{k',n'm'}
    (``docs/theory/td_agw.md``, kernel), s_H = ``hartree``, s_W = ``sex``.

    Parameters
    ----------
    mesh_xy : Mesh
        The run's square ('x','y') mesh; every operand of ``model`` lives on it.
    model : dict
        The bundle of :func:`assemble_td_model`.
    sex, hartree : bool
        Keep the screened-exchange (−W) and the Hartree (+w_s V̄) terms.

    Returns
    -------
    apply : callable
        ``apply(drho)``: ``drho`` (b, nk, nb_pad, nb_pad) complex128 at
        :data:`TD_STATE_SPEC`, k in the model's flat k order; returns
        ΔΣ of the same shape and sharding, Ry.  One compiled program per
        static signature (mesh, k grid, spinor extent, terms) and per shape
        of ``drho``; the model's arrays are runtime operands.
    """
    from ffi.fft import kconv_backend
    prog = _td_program(mesh_xy, tuple(int(n) for n in model["kgrid"]),
                       int(model["nspinor"]), bool(sex), bool(hartree), kconv_backend(mesh_xy))
    ops = (model["psi_X"], model["psi_Y"], model["W_R"], model["V_bar"])

    def apply(drho):
        return prog(drho, *ops)
    return apply


# ===========================================================================
# The bundle
# ===========================================================================

def assemble_td_model(psi, W_R, V_bar, _deprecated_v_G=None, *, mesh_xy: Mesh, kgrid, k_frac,
                      band_lo: int, n_bands: int, n_rmu: int, receipts=None) -> dict:
    """The model bundle from its three physical operands ``(psi, W_R, V_bar)``.

    Parameters
    ----------
    psi : jax.Array
        (nk, n_bands or more, ns, nmu_pad) c128 — ψ of the window at the
        centroids, k in flat C order of ``kgrid``; μ already padded with
        zeros to ``padded_mu_extent(n_rmu, mesh_xy)``.  Bands past
        ``n_bands`` are dropped, then the band axis is zero-padded to the mesh.
    W_R : jax.Array
        (nmu_pad, nmu_pad, nkx, nky, nkz) at ``P('x','y',None,None,None)``, Ry.
    V_bar : jax.Array
        (nmu_pad, nmu_pad) at ``P('x','y')`` — head-less bare Coulomb matrix
        ``V_qmunu[q=0]`` in Ry, zero on pad slots.  (Deprecated legacy 4-arg
        callers passing ``(zeta_G, v_G)`` are contracted into ``V_bar`` here;
        neither ``zeta_G``, ``v_G`` nor ``M`` is stored in the bundle.)
    kgrid : (3,) ints;  k_frac : (nk, 3) float — k of each psi row.
    band_lo, n_bands, n_rmu : int — absolute first band (0-based), window
        width and logical centroid count.
    """
    kgrid = tuple(int(n) for n in kgrid)
    nk = int(np.prod(kgrid))
    if int(psi.shape[0]) != nk:
        _refuse("td_model_k_axis", f"psi k extent {psi.shape[0]}",
                f"prod(kgrid) = {nk}", "sample ψ on the full k grid")
    nmu_pad = padded_mu_extent(int(n_rmu), mesh_xy)
    sh = make_bse_shardings(mesh_xy)
    if _deprecated_v_G is not None:
        zeta_G, v_G = V_bar, _deprecated_v_G
        if int(zeta_G.shape[0]) != nmu_pad:
            _refuse("td_model_mu_axis", f"zeta_G μ extent {zeta_G.shape[0]}",
                    f"{nmu_pad} (n_rmu={n_rmu} padded to the mesh)",
                    "pad μ with zeros to padded_mu_extent before assembly")
        V_bar = _v_bar_from_zeta_kernel(sh.V)(zeta_G, v_G)
    for name, a, ax in (("psi", psi, 3), ("W_R", W_R, 0), ("W_R", W_R, 1),
                        ("V_bar", V_bar, 0), ("V_bar", V_bar, 1)):
        if int(a.shape[ax]) != nmu_pad:
            _refuse("td_model_mu_axis", f"{name} μ extent {a.shape[ax]}",
                    f"{nmu_pad} (n_rmu={n_rmu} padded to the mesh)",
                    "pad μ with zeros to padded_mu_extent before assembly")
    if tuple(int(n) for n in W_R.shape[2:]) != kgrid:
        _refuse("td_model_w_grid", f"W_R k grid {tuple(W_R.shape[2:])}",
                f"{kgrid}", "densify W to the model's k grid first")
    band_mult = math.lcm(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))
    psi_X = _slice_pad_band_kernel(int(n_bands), band_mult, sh.psi_x)(psi)
    psi_Y = _reshard_kernel(sh.psi_y)(psi_X)
    V_bar_sh = (
        V_bar if getattr(V_bar, "sharding", None) == sh.V
        else _reshard_kernel(sh.V)(V_bar)
    )
    return dict(psi_X=psi_X, psi_Y=psi_Y, W_R=W_R, V_bar=V_bar_sh,
                kgrid=kgrid, nspinor=int(psi.shape[2]), n_bands=int(n_bands),
                nb_pad=int(psi_X.shape[1]), band_lo=int(band_lo),
                n_rmu=int(n_rmu), k_frac=np.asarray(k_frac, dtype=np.float64),
                units="Ry", receipts=dict(receipts or {}))


def pad_td_state(drho: np.ndarray, model: dict) -> np.ndarray:
    """Host (b, nk, n_bands, n_bands) → the carrier (b, nk, nb_pad, nb_pad), zero pad."""
    nb, nbp = int(model["n_bands"]), int(model["nb_pad"])
    out = np.zeros(drho.shape[:2] + (nbp, nbp), dtype=np.complex128)
    out[:, :, :nb, :nb] = drho
    return out


def strip_td_state(x: np.ndarray, model: dict) -> np.ndarray:
    """Carrier (b, nk, nb_pad, nb_pad) → the logical (b, nk, n_bands, n_bands)."""
    nb = int(model["n_bands"])
    return np.asarray(x)[:, :, :nb, :nb]


def flat_k_rows(k_frac, kgrid, *, tol: float = 1e-6) -> np.ndarray:
    """Flat C-order grid row of each fractional k; refuses off-grid or repeated k.

    ``rows[i] = ix·nky·nkz + iy·nkz + iz`` with ``k_frac[i] ≡ (ix/nkx, iy/nky,
    iz/nkz) mod 1``.  The k-convolution of the W term runs on this order, so
    a shifted or incomplete grid cannot be mapped and refuses (TASTE 4: no
    nearest-k fallback).
    """
    kgrid = np.asarray([int(n) for n in kgrid])
    k = np.asarray(k_frac, dtype=np.float64)
    idx = k * kgrid[None, :]
    rnd = np.round(idx)
    if np.max(np.abs(idx - rnd), initial=0.0) > tol:
        _refuse("td_k_on_grid", f"max |k·N - round| = {np.max(np.abs(idx - rnd)):.2e}",
                f"an unshifted {tuple(kgrid)} grid (tol {tol})",
                "use a Γ-centred full-grid WFN")
    ijk = rnd.astype(np.int64) % kgrid[None, :]
    rows = (ijk[:, 0] * kgrid[1] + ijk[:, 1]) * kgrid[2] + ijk[:, 2]
    if not np.array_equal(np.sort(rows), np.arange(int(np.prod(kgrid)))):
        _refuse("td_k_full_grid", f"{len(set(rows.tolist()))} distinct grid rows of {len(rows)} k",
                f"every one of the {int(np.prod(kgrid))} grid points once",
                "use a full-grid (nosym) WFN")
    return rows


def dense_td_kernel(apply, model: dict, *, mesh_xy: Mesh, batch: int = 64) -> np.ndarray:
    """K_{knm,k'n'm'} (Ry, model k order, logical bands) by applying ``apply`` to unit δρ.

    Column (k', n', m') of K is ``apply(e_{k'n'm'})``: the dense kernel IS the
    model's operator, sampled, so a propagator using K and one calling
    ``apply`` differ only by summation order.  ``N = nk·n_bands²`` columns in
    batches of ``batch``; the result is host (nk, nb, nb, nk, nb, nb)
    complex128 on every process.  For small windows only (N² ·16 B).
    """
    nk = int(np.prod(model["kgrid"]))
    nb = int(model["n_bands"])
    n = nk * nb * nb
    st = td_state_sharding(mesh_xy)
    rep = _reshard_kernel(NamedSharding(mesh_xy, P()))
    K = np.zeros((n, n), dtype=np.complex128)
    for j0 in range(0, n, batch):
        cols = np.arange(j0, min(j0 + batch, n))
        e = np.zeros((len(cols), n), dtype=np.complex128)
        e[np.arange(len(cols)), cols] = 1.0
        x = pad_td_state(e.reshape(len(cols), nk, nb, nb), model)
        xd = jax.make_array_from_callback(x.shape, st, lambda i: x[i])
        y = np.asarray(rep(apply(xd)).addressable_data(0))
        K[:, cols] = strip_td_state(y, model).reshape(len(cols), n).T
    return K.reshape(nk, nb, nb, nk, nb, nb)


# ===========================================================================
# Producers
# ===========================================================================

def sample_window_psi(wfn_file: str, centroid_indices, bands, mesh_xy: Mesh, *,
                      kgrid, n_rmu_pad: int):
    """ψ_{nk,s}(r_μ) of ``bands`` from a full-grid WFN.h5, in its own gauge.

    The plane-wave coefficients are the file's own (``k='ibz'``: no unfold,
    no symmetry rotation), sampled exactly as the GW run samples them
    (``wfn_transforms.gflat_to_rmu``, ortho norm, Bloch phase from the
    loader's k table), so the band gauge is the file's — the gauge of every
    dipole and energy a TDGW run reads from that file.

    Parameters
    ----------
    wfn_file : str — a BerkeleyGW WFN.h5 holding every point of ``kgrid``.
    centroid_indices : (n_rmu, 3) int — FFT-grid indices, canonical order.
    bands : (b_lo, b_hi) — absolute 0-based, half open.
    kgrid : (3,) ints;  n_rmu_pad : int — μ carrier extent.

    Returns
    -------
    psi : jax.Array
        (nk, b_hi-b_lo, ns, n_rmu_pad) c128 at ``P(None,None,None,'x')``,
        rows in flat C order of ``kgrid``.
    k_frac : (nk, 3) — the file's k of each row.
    rows : (nk_file,) — flat row of each file k (:func:`flat_k_rows`).
    """
    from wfn_loader import WfnLoader
    from common.wfn_layout import band_sphere_spec
    from common.wfn_transforms import gflat_to_rmu
    kgrid = tuple(int(n) for n in kgrid)
    wfn = WfnLoader(wfn_file, mesh=mesh_xy)
    try:
        if int(wfn.nkpts) != int(np.prod(kgrid)):
            _refuse("td_wfn_full_grid", f"{wfn_file}: {int(wfn.nkpts)} k points",
                    f"the full {kgrid} grid ({int(np.prod(kgrid))} k)",
                    "give TDGW's own full-grid (nosym) WFN.h5")
        k_file = np.asarray(wfn.kvecs(k="ibz"))
        rows = flat_k_rows(k_file, kgrid)
        b_lo, b_hi = int(bands[0]), int(bands[1])
        psi_G = wfn.load(bands=(b_lo, b_hi), k="ibz", sharding=band_sphere_spec())
        g_index = wfn.box_index_dev(k="ibz", mesh=mesh_xy)
        r_mu = np.asarray(centroid_indices, dtype=np.int32)
        from common.collectives import device_put_process_local
        k_dev = (
            device_put_process_local(np.ascontiguousarray(k_file), NamedSharding(mesh_xy, P()))
            if mesh_xy is not None else jnp.asarray(k_file)
        )
        psi_b = gflat_to_rmu(psi_G, g_index, r_mu, mesh=mesh_xy,
                             fft_grid=tuple(int(s) for s in wfn.fft_grid),
                             kvecs_frac=k_dev, norm="ortho")
        nb, n_rmu = b_hi - b_lo, int(r_mu.shape[0])
        order = np.argsort(rows)                 # file row of each flat grid row
        out = NamedSharding(mesh_xy, P(None, None, None, "x"))

        @functools.partial(jax.jit, out_shardings=out)
        def _finish(a, order_):
            a = jnp.take(a[:, :nb], order_, axis=0)
            return jnp.pad(a, ((0, 0), (0, 0), (0, 0), (0, n_rmu_pad - n_rmu)))
        order_dev = (
            device_put_process_local(np.ascontiguousarray(order, dtype=np.int32),
                                     NamedSharding(mesh_xy, P()))
            if mesh_xy is not None else jnp.asarray(order, dtype=np.int32)
        )
        psi = _finish(psi_b, order_dev)
        return psi, k_file[order], rows
    finally:
        wfn.close()


def load_td_model(input_file: str, mesh_xy: Mesh, *, bands, wfn_file: str | None = None,
                  zeta_file: str | None = None, n_occ: int | None = None,
                  degeneracy_mode: str | None = None, eqp_file: str | None = None,
                  velocity_file: str | None = None, velocity_full_window: bool = False,
                  velocity_position_fix: bool = False,
                  keep_window: bool = False,
                  keep_exchange_crosscheck: bool = False) -> dict:
    """The model bundle from a GW restart: W and V̄ from the restart, ψ from TDGW's WFN.

    W(q) (with its q = 0 head) comes from the BSE restart loader
    (``bse_loading.load_bse_data_from_restart_sharded``, so a deck with
    ``kgrid_fine`` delivers the densified W and ψ), ψ from ``wfn_file`` when
    given (:func:`sample_window_psi`, TDGW's gauge) and from the restart
    otherwise, and the head-less Hartree matrix ``V_bar`` directly from the
    restart's stored ``V_qmunu[q=0]`` (``read_interaction_gamma(restart_file,
    "bare", mesh_xy)`` — zero ``zeta_q.h5`` read).

    Parameters
    ----------
    input_file : str — the GW deck of the restart.
    bands : (b_lo, b_hi) — the TD window, absolute 0-based, half open; it
        must straddle n_occ and close degenerate multiplets at both edges.
    wfn_file : str, optional — TDGW's full-grid WFN.h5.
    zeta_file : str, optional — deprecated and ignored (Hartree now reads
        ``V_bar`` directly from the restart's ``V_qmunu[q=0]``).
    eqp_file : str, optional — BerkeleyGW ``eqp.dat``, the BSE run's ``eqp_corrections``.
        On a ``kgrid_fine`` deck it enters the loader's htransform, so the
        fine ψ are the quasiparticle f(H) states (the states of a
        ``bse_jax eqp_corrections`` run on the same deck) and the fine ε are QP.  On a
        coarse deck ψ stay the restart's (or ``wfn_file``'s) and the file
        only sets ``window``'s energies (``keep_window``).
    velocity_file : str, optional — the coarse WFN's ``dipole.h5``
        (``bse_jax dipole_file``).  The loader reads it on the densified route
        only; refuses on a coarse deck and with a loader that has no
        ``velocity_file``.
    velocity_full_window : bool — ask the loader for the velocity over every
        window pair (vv', cc' and cv); refuses when the loader has no such
        option.  Needs ``velocity_file``.
    velocity_position_fix : bool — with ``eqp_file``, the loader's opt-in
        exact position of the fine QP states (``bse_jax
        dipole_position_fix``; CrI3-type QP ladders) instead of
        ``v/ΔE_RQ``; forwarded only, refuses (GATE td_velocity_position_fix)
        without ``velocity_file`` or with a loader that has no such option.
    keep_window : bool — keep the loader's window as ``model["window"]``:
        ``eps_v``/``eps_c`` (Ry, the loader's padded (nk, n_pad) layout,
        window bands ascending, pad slots the loader's sentinel), ``n_occ``,
        ``n_val``, ``n_cond``, ``dipoles`` (the loader's, or None),
        ``densified``, ``eqp_file`` and ``energy_source``.

    All four are off by default, and then the loader call and the bundle are
    those of the previous signature.

    Returns
    -------
    model : dict — :func:`assemble_td_model`'s bundle; ``receipts`` carries
        provenance and the ψ gauge comparison against the restart; the
        cross-check operands are ``V_q0_stored`` (the restart's q = 0
        exchange tile), ``V_q0_bse`` (the BSE loader's, stored + the vhead
        head) and ``g0_X`` (the head vector), all (nmu_pad, …) on the mesh;
        ``window`` with ``keep_window``.
    """
    from bse.bse_gmres import ensure_W_R
    from bse.bse_loading import load_bse_data_from_restart_sharded
    from bse.bse_window import resolve_n_occ
    from common.band_degeneracy import DEFAULT_MODE
    from file_io.restart_bundle import (_find_restart_file, read_coulomb_policy_from_h5,
                                        read_interaction_gamma, read_metadata)
    from gw.gw_config import LorraxConfig
    from file_io.centroids import load_centroid_basis, refuse_lattice_rows
    from file_io.wfn_basis import centroid_table_md5
    from wfn_loader import WfnLoader

    restart_file = _find_restart_file(input_file)
    header = read_metadata(restart_file)
    bw = header.get("band_window")
    if bw is not None and int(np.asarray(bw).reshape(-1)[0]) != 0:
        _refuse("td_band_origin", f"band_window[0] = {int(np.asarray(bw).reshape(-1)[0])}",
                "0 (absolute band indexing)", "use a restart whose window starts at band 0")
    n_occ = resolve_n_occ(header["energies"], n_occ=n_occ, input_file=input_file)
    b_lo, b_hi = int(bands[0]), int(bands[1])
    if not b_lo < n_occ < b_hi:
        _refuse("td_window_gap", f"bands [{b_lo}, {b_hi}) with n_occ={n_occ}",
                "b_lo < n_occ < b_hi", "give a window that straddles the gap")
    n_val, n_cond = n_occ - b_lo, b_hi - n_occ
    densifies = None
    if velocity_file is not None:
        densifies = _deck_densifies(input_file, header)
    data = load_bse_data_from_restart_sharded(
        restart_file, n_val, n_cond, mesh_xy=mesh_xy, input_file=input_file,
        n_occ=n_occ, degeneracy_mode=degeneracy_mode or DEFAULT_MODE,
        **_loader_options(load_bse_data_from_restart_sharded, eqp_file=eqp_file,
                          velocity_file=velocity_file,
                          velocity_full_window=velocity_full_window,
                          velocity_position_fix=velocity_position_fix, densifies=densifies))
    if (int(data["n_val"]), int(data["n_cond"])) != (n_val, n_cond):
        _refuse("td_window_resolved", f"loader window {data['n_val']}v x {data['n_cond']}c",
                f"{n_val}v x {n_cond}c", "close the multiplets at both window edges")
    ensure_W_R(data, True, mesh_xy, consume_W_q=True)
    _wq0_unused = data.pop("_W_q0_for_precond", None)
    if (isinstance(_wq0_unused, jax.Array)
            and _wq0_unused is not data.get("W_R")
            and not _wq0_unused.is_deleted()):
        _wq0_unused.delete()
    _w_r_td = data.get("W_R")
    if (isinstance(_w_r_td, jax.Array) and not isinstance(_w_r_td, jax.core.Tracer)
            and jnp.dtype(_w_r_td.dtype) == jnp.dtype(jnp.complex128)):
        from bse.bse_stack_matvec import maybe_real_w_r, _agreed_w_room_limit
        from common.gpu_utils import device_budget_bytes
        _w_local_b = int(_w_r_td.nbytes) // max(int(mesh_xy.size), 1)
        _w_room_lim = _agreed_w_room_limit(device_budget_bytes())
        if (_w_local_b // 2) <= _w_room_lim:
            _w_eff_td = maybe_real_w_r(_w_r_td, mesh_xy)
            if _w_eff_td is not _w_r_td:
                data["W_R"] = _w_eff_td
                if not _w_r_td.is_deleted():
                    _w_r_td.delete()
    kgrid = (int(data["nkx"]), int(data["nky"]), int(data["nkz"]))
    n_rmu, n_rmu_pad = int(data["n_rmu"]), int(data["n_rmu_pad"])
    psi_restart = _concat_vc_band_kernel(
        int(n_val), int(n_cond), NamedSharding(mesh_xy, P(None, None, None, "x"))
    )(data["psi_v_X"], data["psi_c_X"])
    cfg = LorraxConfig.from_input_file(input_file)
    deck_wfn = WfnLoader(cfg.paths.wfn_file)
    try:
        receipts = dict(restart_file=os.path.abspath(restart_file), n_occ=int(n_occ),
                        bands=(b_lo, b_hi), densified=bool(data.get("densified", False)))
        if wfn_file is not None:
            if data.get("densified", False):
                _refuse("td_wfn_densified", "wfn_file with a kgrid_fine deck",
                        "ψ from one source", "drop wfn_file (the densified ψ is the htransform's)")
            centroids = load_centroid_basis(cfg.paths.centroids_file, deck_wfn.fft_grid,
                                            sym=deck_wfn.symmetry())
            refuse_lattice_rows(centroids.lattice, deck_wfn.fft_grid, "TD-GW sampling")
            idx = np.asarray(centroids.centroid_indices)
            digest = header["centroid_hashes"].get("charge")
            if digest is not None and str(np.asarray(digest).astype(str)) != centroid_table_md5(
                    idx, centroids.lattice, deck_wfn.fft_grid):
                _refuse("td_centroids_md5", "deck centroids differ from the restart's",
                        "the restart's centroid table", "point the deck at the restart's centroids")
            tdgw_wfn = WfnLoader(wfn_file)
            same_grid = tuple(tdgw_wfn.fft_grid) == tuple(deck_wfn.fft_grid)
            same_cell = np.allclose(np.asarray(tdgw_wfn.bvec), np.asarray(deck_wfn.bvec), atol=1e-8)
            tdgw_wfn.close()
            if not (same_grid and same_cell):
                _refuse("td_wfn_geometry", f"fft_grid {tuple(tdgw_wfn.fft_grid)}, same_cell={same_cell}",
                        f"the restart WFN's fft_grid {tuple(deck_wfn.fft_grid)} and cell",
                        "generate TDGW's WFN from the GW run's SCF and cutoff")
            psi, k_frac, _ = sample_window_psi(wfn_file, idx, (b_lo, b_hi), mesh_xy,
                                               kgrid=kgrid, n_rmu_pad=n_rmu_pad)
            receipts["psi_source"] = os.path.abspath(wfn_file)
            receipts["psi_vs_restart"] = _gauge_receipt(psi, psi_restart, mesh_xy)
        else:
            psi = psi_restart
            # The loader's flat k axis is reshaped to (nkx, nky, nkz) by the W
            # convolution, so its rows are the C-order grid, coarse or densified.
            k_frac = _c_order_k(kgrid)
            if not data.get("densified", False):
                flat_k_rows(np.asarray(deck_wfn.kvecs(k="full_bz")), kgrid)   # full, unshifted grid
            receipts["psi_source"] = "restart"
        coulomb = _coulomb_from_policy(read_coulomb_policy_from_h5(restart_file), deck_wfn,
                                       restart_file)
    finally:
        deck_wfn.close()
    V_bar = read_interaction_gamma(restart_file, "bare", mesh_xy)
    hr = dict(
        source="restart V_qmunu[q=0]",
        restart_file=os.path.abspath(restart_file),
        n_rmu=int(n_rmu),
        n_rmu_pad=int(n_rmu_pad),
        sys_dim=int(coulomb["sys_dim"]),
    )
    if zeta_file is not None:
        hr["deprecated_zeta_file_ignored"] = os.path.abspath(zeta_file)
    receipts["hartree"] = hr
    receipts["coulomb"] = {k: v for k, v in coulomb.items() if np.isscalar(v) or v is None}
    model = assemble_td_model(psi, data["W_R"], V_bar, mesh_xy=mesh_xy, kgrid=kgrid,
                              k_frac=k_frac, band_lo=b_lo, n_bands=b_hi - b_lo,
                              n_rmu=n_rmu, receipts=receipts)
    if keep_exchange_crosscheck:
        model["V_q0_stored"] = model["V_bar"]
        model["V_q0_bse"] = data["V_q0"]
        model["g0_X"] = data["g0_X"]
    else:
        for _unused_k in ("V_q0", "g0_X", "g0_Y"):
            _arr = data.pop(_unused_k, None)
            if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                _arr.delete()
    for name, path in (("eqp_file", eqp_file), ("velocity_file", velocity_file)):
        if path is not None:
            receipts[name] = os.path.abspath(path)
    if velocity_full_window:
        receipts["velocity_full_window"] = True
    if keep_window:
        model["window"] = _window_record(
            data, restart_file=restart_file, input_file=input_file, n_occ=n_occ,
            eqp_file=eqp_file, mesh_xy=mesh_xy,
            degeneracy_mode=degeneracy_mode or DEFAULT_MODE)
    return model


def _deck_densifies(input_file: str, header: dict) -> bool:
    """True when the deck's ``kgrid_fine`` differs from the restart's grid (the loader's own test).

    A ``kgrid_fine_shift`` refuses: the TD-aGW system builds its k list
    Γ-centred (``td_system``), so it does not take a shifted fine grid yet.
    """
    from bse.bse_densify import _resolve_kgrid_fine, _resolve_kgrid_fine_shift
    if any(_resolve_kgrid_fine_shift(input_file)):
        raise ValueError("GATE td_kgrid_fine_shift: TD-aGW does not take a shifted fine "
                         "grid yet; remove kgrid_fine_shift from the deck")
    fine = _resolve_kgrid_fine(None, input_file)
    coarse = tuple(int(n) for n in np.asarray(header["grid"]).reshape(-1)[:3])
    return fine is not None and tuple(int(n) for n in fine) != coarse


def _loader_options(loader, *, eqp_file=None, velocity_file=None,
                    velocity_full_window: bool = False,
                    velocity_position_fix: bool = False, densifies=None) -> dict:
    """The optional keywords :func:`load_td_model` forwards to the BSE loader.

    Empty at the defaults, so the default call is the loader's own.  The
    velocity keywords are forwarded only to a loader that declares them, and
    only on the densified route (``densifies``), the one route on which the
    loader reads the velocity; elsewhere the request refuses by name instead
    of being dropped.
    """
    import inspect
    params = inspect.signature(loader).parameters
    out = {}
    if eqp_file is not None:
        out["eqp_file"] = os.path.abspath(eqp_file)
    if velocity_full_window and velocity_file is None:
        _refuse("td_velocity_full_window", "velocity_full_window=True, velocity_file=None",
                "a velocity_file", "pass the coarse WFN's dipole.h5 (bse_jax dipole_file)")
    if velocity_file is not None:
        if "velocity_file" not in params:
            _refuse("td_velocity_loader", f"{loader.__module__}.{loader.__name__} has no "
                    "velocity_file", "a loader that carries the velocity through the "
                    "htransform (BSEDIP feat/bse-kgrid-dipoles-2026-10-16)",
                    "run from a checkout that merges the BSEDIP loader")
        if not densifies:
            _refuse("td_velocity_route", "velocity_file on a deck without a densifying "
                    "kgrid_fine", "a kgrid_fine deck (the loader reads the velocity there "
                    "only)", "slice the coarse dipole.h5 with absorption_common.window_dipoles")
        out["velocity_file"] = os.path.abspath(velocity_file)
    if velocity_full_window:
        if "velocity_full_window" not in params:
            _refuse("td_velocity_full_window_loader", f"{loader.__module__}."
                    f"{loader.__name__} has no velocity_full_window",
                    "a loader that returns the velocity over every window pair "
                    "(vv', cc' and cv)", "add velocity_full_window to the BSE loader")
        out["velocity_full_window"] = True
    if velocity_position_fix:
        if velocity_file is None or "velocity_position_fix" not in params:
            _refuse("td_velocity_position_fix", f"velocity_position_fix=True with velocity_file="
                    f"{velocity_file!r} on {loader.__module__}.{loader.__name__}",
                    "a densified bundle whose loader carries the velocity "
                    "(velocity_position_fix)", "drop lorrax.dipole_position_fix, or use a "
                    "kgrid_fine deck")
        out["velocity_position_fix"] = True
    return out


def _window_record(data: dict, *, restart_file: str, input_file: str, n_occ: int,
                   eqp_file, mesh_xy: Mesh, degeneracy_mode: str) -> dict:
    """``model["window"]``: the loader's window energies, occupation and dipoles.

    On the densified route the loader's ε already carry ``eqp_file`` (its
    htransform).  On a coarse deck with ``eqp_file`` they are re-sliced as
    ``bse_jax eqp_corrections`` does (``bse_window.apply_eqp_and_reslice_bands``); a
    QP gap that moves ``n_occ`` refuses, since ψ hold the DFT window.
    """
    densified = bool(data.get("densified", False))
    n_val, n_cond = int(data["n_val"]), int(data["n_cond"])
    eps_v, eps_c = data["eps_v"], data["eps_c"]
    if densified:
        source = "htransform (eqp)" if eqp_file is not None else "htransform (dft)"
    elif eqp_file is not None:
        from bse.bse_window import apply_eqp_and_reslice_bands
        grid_x, grid_y = mesh_xy.devices.shape
        eps_v, eps_c, n_occ_eff = apply_eqp_and_reslice_bands(
            restart_file, eqp_file, input_file, n_val, n_cond, n_occ, grid_x, grid_y,
            degeneracy_mode=degeneracy_mode)
        if int(n_occ_eff) != int(n_occ):
            _refuse("td_eqp_n_occ", f"n_occ {n_occ_eff} on the QP spectrum of {eqp_file}",
                    f"the DFT window's n_occ {n_occ}",
                    "pass n_occ, or a window whose QP and DFT occupations agree")
        source = "eqp re-slice (bse_window.apply_eqp_and_reslice_bands)"
    else:
        source = "restart"
    return dict(eps_v=eps_v, eps_c=eps_c, n_occ=int(n_occ), n_val=n_val, n_cond=n_cond,
                dipoles=data.get("dipoles"), densified=densified,
                eqp_file=None if eqp_file is None else os.path.abspath(eqp_file),
                energy_source=source)


def _c_order_k(kgrid) -> np.ndarray:
    """(nk, 3) fractional k of the flat C-order grid, row i = (ix, iy, iz)/N."""
    return np.stack(np.meshgrid(*[np.arange(int(n)) / int(n) for n in kgrid], indexing="ij"),
                    -1).reshape(-1, 3)


def _coulomb_from_policy(policy, wfn, restart_file) -> dict:
    """The restart's Coulomb metadata from its ``coulomb_policy`` stamp.

    ``V_bar`` is read directly from the restart's stored ``V_qmunu[q=0]`` so it
    automatically matches whatever Coulomb kernel (including ``use_bgw_vcoul``)
    built V and W.
    """
    if not policy or not str(policy.get("sys_dim", "")).strip():
        _refuse("td_coulomb_policy", f"{restart_file}: no coulomb_policy sys_dim stamp",
                "a stamped restart", "regenerate the restart with a current GW run")
    from vcoul import CoulombGeometry
    geo = CoulombGeometry.from_wfn(wfn)          # the V_q writer's geometry (gw_init)
    cut = str(policy.get("bare_coulomb_cutoff", "")).strip()
    bgw = str(policy.get("use_bgw_vcoul", "")).strip().lower() in ("true", "1", "yes")
    return dict(sys_dim=int(policy["sys_dim"]), bvec=np.asarray(geo.bvec, dtype=np.float64),
                cell_volume=float(geo.cell_volume), bdot=None,
                bare_coulomb_cutoff_ry=float(cut) if cut else None,
                use_bgw_vcoul=bgw)


def _gauge_receipt(psi_a, psi_b, mesh_xy) -> dict:
    """max |ψ_a − ψ_b| and max |ψ_b| over the whole window, replicated scalars."""
    @functools.partial(jax.jit, out_shardings=NamedSharding(mesh_xy, P()))
    def _m(a, b):
        return jnp.max(jnp.abs(a - b)), jnp.max(jnp.abs(b)), jnp.max(
            jnp.abs(jnp.abs(a) - jnp.abs(b)))
    d, n, dmod = (float(np.asarray(x)) for x in _m(psi_a, psi_b))
    return dict(max_abs_diff=d, max_abs=n, max_modulus_diff=dmod)
