"""True G-space f-sum-rule Hybertsen-Louie plasmon-pole model (HL-PPM) projected into ISDF.

Implements BerkeleyGW ``frequency_dependence 1`` (Hybertsen & Louie PRB 34, 5390 (1986);
Zhang et al. PRB 40, 3162 (1989); Deslippe et al. CPC 183, 1269 (2012)) in plane-wave
G-space from static ISDF screening ``(V_q, W_0_q)``, valence charge density ``rho(G)``,
and streaming ``zeta_q(G)`` (live ``ZetaG`` without requiring ``write_zeta = true``, or
on-disk ``zeta_q.h5``), then projects the exact G-space HL-GPP correlation interaction
onto ``K`` shared real poles plus an exact static invalid/tail interaction in ISDF space:

    epsinv_{G,G'}(q, 0) - delta_{G,G'} = v(q+G) [Z_q chi^mu(q) Z_q^H]_{G,G'}
    chi^mu(q) = V_q^+ (W_0(q) - V_q) V_q^+ = B_q K_q B_q^H
    Omega^2_{G,G'}(q) = (16 pi / V_cell) * [(q+G).(q+G') / |q+G|^2] * rho_phys(G - G')
    lambda_{G,G'}(q) = Omega^2_{G,G'}(q) / (delta_{G,G'} - epsinv_{G,G'}(q, 0))
    cos(phi) = Re(lambda) / |lambda| > 1e-4  =>  wtilde^2 = |lambda| / cos(phi)

For every valid G-space mode ``(G, G')`` with pole ``wtilde``, non-negative rational
interpolation weights ``c_p(wtilde)`` onto ``K`` shared positive real poles
``w_0 < ... < w_{K-1}`` (exact at ``z = 0`` and ``z = i * wtilde``, smooth ``O(w^2)``
low-frequency vanishing for forbidden reflections, smooth high-frequency blend into the
static limit) plus invalid-mode policy (BGW ``invalid_gpp_mode`` 3=static_limit,
0=zero, 2=2ry) are accumulated in bounded ``B_G x B_G`` G-tiles directly onto 2D
square-mesh ``P('x', 'y')`` ISDF faces:

    W_st(q) = Z_q^H [ Wc0_G(q) * c_st(q) ] Z_q
    R_p(q)  = (-0.5 * w_p) * Z_q^H [ Wc0_G(q) * c_p(q) ] Z_q

Memory & scaling guarantees:
- Strictly 1 IBZ q-point at a time: O(N_q^0) device memory during construction.
- Bounded G-tile width B_G: zero O(N_G^2) allocation on device or host.
- Pure 2D square-mesh P('x', 'y') faces for chi^mu, R_p(q), W_st(q): zero replicated
  O(N_mu^2) arrays; distributes seamlessly across P = p x p devices.
- Supports host/disk spilling of R_p(q) and W_st(q) via ``QHostSpill``/``QDiskSpill``
  for large-centroid runs, consumed by ``SharedPoleSource`` in ``gw.mpa.sigma``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import math
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from lxkit import ordered_psum

from common import timing
from common.collectives import (
    device_put_process_local,
    device_put_process_local_cached,
    is_disk_spill,
    is_host_spill,
    release_host_spill,
    to_transpose_partner,
    write_q_host_slice,
)
from common.log import get_logger

log = get_logger(__name__)

#: Default number of shared real poles for G-space HL-PPM -> ISDF projection.
#: Benchmarks on Si (centrosymmetric) and GaAs (non-centrosymmetric) show K=24
#: matches exact BGW G-space HL-PPM to < 0.8 meV on VBM, CBM, and fundamental gap.
HL_PPM_DEFAULT_N_POLES = 24

#: Default whitening cutoff for V^+ in chi^mu = V^+ (W_0 - V) V^+ (matches epsmat_export).
HL_PPM_V_RCOND = 1.0e-8

#: Zhang et al. / BerkeleyGW complex HL-GPP cosine threshold (Sigma/mtxel_cor.f90).
HL_GPP_COS_PHI_TOL = 1.0e-4

#: Thresholds for I_eps and |lambda| validity in complex HL-GPP.
HL_GPP_IEPS_TOL = 1.0e-12
HL_GPP_LAMBDA_TOL = 1.0e-12

#: Target per-tile byte ceilings for G-block streaming (keeps O(N_G^0) peak memory).
_TILE_GG_BYTES = 32 << 20
_TILE_Z_BYTES = 64 << 20


def invalid_mode_code(invalid_mode: str) -> int:
    """Map LORRAX ``ppm_invalid_mode`` string to BGW integer code (0, 2, 3)."""
    tok = str(invalid_mode or "static_limit").strip().lower()
    if tok in ("static_limit", "infinity"):
        return 3
    if tok in ("zero", "skip"):
        return 0
    if tok == "2ry":
        return 2
    if tok == "imaginary":
        raise NotImplementedError(
            "ppm_invalid_mode='imaginary' (BGW mode 1) is not supported on the real-pole HL-PPM path."
        )
    raise ValueError(
        f"ppm_invalid_mode must be static_limit/infinity/zero/skip/2ry; got {invalid_mode!r}"
    )


def default_hl_pole_nodes_ry(
    num_electrons: float,
    cell_volume: float,
    *,
    n_poles: int = HL_PPM_DEFAULT_N_POLES,
) -> np.ndarray:
    """Construct ascending geometric shared pole grid ``(K,)`` in Ry scaled by bulk ``omega_p``."""
    k = int(n_poles)
    if k < 2:
        raise ValueError(f"HL-PPM shared pole count must be >= 2; got {k}")
    ne = float(num_electrons)
    vol = float(cell_volume)
    if math.isfinite(ne) and math.isfinite(vol) and ne > 0.0 and vol > 0.0:
        wp = math.sqrt(16.0 * math.pi * ne / vol)
    else:
        wp = 1.0
    wp = max(wp, 0.1)
    w_lo = max(0.05 * wp, 0.02)
    w_hi = max(35.0 * wp, w_lo * 100.0)
    return np.ascontiguousarray(np.geomspace(w_lo, w_hi, k), dtype=np.float64)


def choose_g_tile_size(
    max_ng: int,
    mu_pad: int,
    mesh_xy: Mesh,
    *,
    max_gg_bytes: int = _TILE_GG_BYTES,
    max_z_bytes: int = _TILE_Z_BYTES,
) -> int:
    """Pick one fixed G-tile width ``B_G`` bounding ``(B_G, B_G)`` and ``(B_G, mu/p)`` tiles."""
    p = max(1, int(mesh_xy.shape["x"]))
    ng_m = max(1, int(max_ng))
    bg_gg = max(16, int(math.isqrt(max(1, int(max_gg_bytes) // 16))))
    mu_loc = max(1, int(mu_pad) // p)
    bg_z = max(16, int(max_z_bytes) // max(1, 16 * mu_loc))
    bg = min(ng_m, bg_gg, bg_z, 1024)
    if ng_m <= bg:
        return ng_m
    # Round down to a clean multiple of 32 for GEMM alignment.
    return max(32, (bg // 32) * 32)


def compute_valence_rho_G_box(
    wfn,
    sym,
    meta,
    mesh_xy: Mesh,
    *,
    config=None,
    occupation_state=None,
    rho_r=None,
    U_qp=None,
    psi_G=None,
) -> jax.Array:
    """Compute symmetrized valence density ``rho_phys(G)`` on ``meta.fft_grid`` (``rho_phys(0) = N_e``).

    Follows ``gw.qsgw_density.rho_from_wfns`` + ``rho_r_to_G`` with exact normalization:
        rho_phys(G) = (Omega_cell / N_r) * sum_r exp(-i G.r) rho(r)
    so ``rho_phys(0, 0, 0) == N_e`` and ``rho_phys(G - G') = int d^3r exp(-i (G-G').r) rho(r)``.
    """
    from common.wfn_layout import band_sphere_spec
    from gw.hartree import (
        _consume_retained_psi_G,
        _hartree_k_chunk_size,
        _k_sub_spec,
        _symmetrise_rho_program,
        star_wedge_kspec,
        wedge_density_occupations,
    )
    from gw.qsgw_density import rho_from_wfns, rho_r_to_G

    grid = tuple(int(g) for g in (meta.fft_grid if meta is not None else wfn.fft_grid))
    cell_volume = float(meta.cell_volume if getattr(meta, "cell_volume", None) else wfn.cell_volume)
    nr = int(np.prod(grid))
    rep = NamedSharding(mesh_xy, P())

    if rho_r is not None:
        rho_r_arr = jnp.asarray(rho_r, dtype=jnp.float64)
        rho_g_raw = rho_r_to_G(rho_r_arr, mesh=mesh_xy)
        return jax.lax.with_sharding_constraint(
            rho_g_raw * (cell_volume / float(nr)), rep
        )

    if wfn is None or sym is None:
        raise ValueError(
            "compute_valence_rho_G_box requires either precomputed rho_r or (wfn, sym)."
        )

    k_spec, _, nk_irr = star_wedge_kspec(wfn, sym)
    f_spin = float(wfn.occupation_state_capacity)
    exact_unit_occ = bool(getattr(wfn, "occupations_are_exact_integer", True))
    if occupation_state is not None:
        f_kn = np.asarray(occupation_state.f_kn, dtype=np.float64)
        # Keep bands carrying nonzero occupation weight.
        occ_max = np.max(np.abs(f_kn), axis=0) if f_kn.ndim == 2 else np.abs(f_kn)
        nz_b = np.flatnonzero(occ_max > 1.0e-12)
        density_band_stop = int(nz_b[-1]) + 1 if nz_b.size else int(getattr(wfn, "nelec", 1))
    elif exact_unit_occ:
        density_band_stop = int(wfn.nelec)
    else:
        density_band_stop = int(wfn.nbands)

    def _k_spec_full_rows() -> np.ndarray:
        if isinstance(k_spec, str) and k_spec == "ibz":
            return np.asarray(sym.ibz_full_idx, dtype=np.int64)
        if isinstance(k_spec, str) and k_spec == "full_bz":
            return np.arange(int(sym.nk_tot), dtype=np.int64)
        if getattr(k_spec, "rows", None) is not None:
            ibz_idx = np.asarray(sym.ibz_full_idx, dtype=np.int64)
            return ibz_idx[np.asarray(k_spec.rows, dtype=np.int64)]
        return np.asarray(k_spec, dtype=np.int64)

    nb_load = min(max(1, density_band_stop), int(wfn.nbands))
    u_qp_aligned = None
    if U_qp is not None:
        u_arr = jnp.asarray(U_qp)
        if u_arr.ndim != 3 or int(u_arr.shape[1]) != int(u_arr.shape[2]):
            raise ValueError(f"U_qp must have shape (nk, nb, nb), got {u_arr.shape}")
        b0_u = int(getattr(meta, "b_id_0", 0) or 0)
        nb_u = int(u_arr.shape[1])
        nb_load = min(int(wfn.nbands), max(nb_load, b0_u + nb_u))
        if int(u_arr.shape[0]) == nk_irr:
            u_k = u_arr
        else:
            k_rows_u = _k_spec_full_rows()
            u_k = u_arr[device_put_process_local(k_rows_u, rep)]
        if b0_u == 0 and nb_u == nb_load:
            u_qp_aligned = u_k
        else:
            u_full = jnp.broadcast_to(
                jnp.eye(nb_load, dtype=u_k.dtype)[None, :, :],
                (nk_irr, nb_load, nb_load),
            )
            nb_fit = min(nb_u, max(0, nb_load - b0_u))
            u_qp_aligned = u_full.at[:, b0_u : b0_u + nb_fit, b0_u : b0_u + nb_fit].set(
                u_k[:, :nb_fit, :nb_fit]
            )
    ns = int(wfn.nspinor)

    from common.gpu_utils import shared_device_room
    agreed_room = int(shared_device_room("hl_ppm rho"))
    if agreed_room <= 0:
        agreed_room = None
    stream_1k = (
        psi_G is None
        and u_qp_aligned is None
        and _hartree_k_chunk_size(
            nk_irr=nk_irr, nb_load=nb_load, ns=ns,
            ngkmax=int(wfn.ngkmax), mesh=mesh_xy, agreed_room=agreed_room,
        ) == 1
        and nk_irr > 1
    )

    owns_psi = False
    if psi_G is None and not stream_1k:
        retained = _consume_retained_psi_G(
            wfn=wfn, k_spec=k_spec, nb_load=nb_load,
            bispinor=False, bispinor_lift=None, mesh=mesh_xy,
        )
        if retained is not None:
            psi_G = retained
            owns_psi = True
        else:
            psi_G = wfn.load(
                bands=(0, nb_load), k=k_spec, sharding=band_sphere_spec(),
                bispinor=False, bispinor_lift=None,
            )
            owns_psi = True
            if hasattr(wfn, "release_read_staging"):
                wfn.release_read_staging()

    box_index = (
        wfn.box_index_dev(k=k_spec, mesh=mesh_xy)
        if hasattr(wfn, "box_index_dev") else wfn.box_index(k=k_spec)
    )
    if occupation_state is not None:
        # Map full-BZ occupations onto the star-wedge k_spec rows.
        _, kweights = wedge_density_occupations(wfn, sym, k_spec, nb_load, nb_load)
        f_full = np.asarray(occupation_state.f_kn, dtype=np.float64)
        k_rows = _k_spec_full_rows()
        occ = np.zeros((nk_irr, nb_load), dtype=np.float64)
        nb_copy = min(nb_load, int(f_full.shape[1]))
        occ[:, :nb_copy] = f_full[k_rows, :nb_copy]
    else:
        occ, kweights = wedge_density_occupations(
            wfn, sym, k_spec, nb_load, density_band_stop,
        )

    sym_perm = sym.fft_grid_pullback(sym.active_symmetry_rows, grid)
    try:
        if not stream_1k:
            rho_r_arr = rho_from_wfns(
                psi_G, occ, kweights, mesh=mesh_xy, box_index=box_index,
                fft_grid=grid, cell_volume=cell_volume,
                spin_degeneracy=f_spin, U=u_qp_aligned,
                sym=sym, sym_perm=sym_perm,
                room_bytes=agreed_room,
            )
        else:
            from common.sphere_fft import SphereBoxPlan
            sphere_tx_rho = SphereBoxPlan.from_box_index(box_index, grid)
            rho_r_arr = None
            for k_idx in range(nk_irr):
                k_sub = _k_sub_spec(k_spec, k_idx, k_idx + 1)
                psi_k = wfn.load(
                    bands=(0, nb_load), k=k_sub, sharding=band_sphere_spec(),
                    bispinor=False, bispinor_lift=None,
                )
                if hasattr(wfn, "release_read_staging"):
                    wfn.release_read_staging()
                try:
                    rho_k = rho_from_wfns(
                        psi_k, occ[k_idx:k_idx + 1], kweights[k_idx:k_idx + 1],
                        mesh=mesh_xy, box_index=box_index[k_idx:k_idx + 1],
                        fft_grid=grid, cell_volume=cell_volume,
                        spin_degeneracy=f_spin, sym=None, sym_perm=None,
                        sphere_tx=sphere_tx_rho, room_bytes=agreed_room,
                    )
                    rho_r_arr = rho_k if rho_r_arr is None else (rho_r_arr + rho_k)
                    jax.block_until_ready(rho_r_arr)
                finally:
                    if isinstance(psi_k, jax.Array) and not psi_k.is_deleted():
                        psi_k.delete()
                    del psi_k
            if sym_perm is not None:
                rho_r_arr = _symmetrise_rho_program(mesh_xy, False)(
                    rho_r_arr,
                    device_put_process_local(np.asarray(sym_perm, dtype=np.int32), rep),
                )
    finally:
        if owns_psi and isinstance(psi_G, jax.Array) and not psi_G.is_deleted():
            psi_G.delete()

    rho_r_f64 = jnp.asarray(rho_r_arr, dtype=jnp.float64)
    rho_g_raw = rho_r_to_G(rho_r_f64, mesh=mesh_xy)
    return jax.lax.with_sharding_constraint(
        rho_g_raw * (cell_volume / float(nr)), rep
    )


# ---------------------------------------------------------------------------
# Distributed 2D square-mesh tiled G-space HL-PPM -> ISDF kernels
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _get_extract_g_tile_program(mesh: Mesh, B_G: int):
    """Return cached jitted kernel: ``(zeta_q, g0, chi_mu) -> (Z_x, Z_y, A_y)``.

    Input shardings:
      - ``zeta_q``: ``(1, mu_pad, ng_pad)`` at ``P(None, ('x','y'), None)``
      - ``g0``: ``()`` int32 replicated
      - ``chi_mu``: ``(1, mu_pad, mu_pad)`` at ``P(None, 'x', 'y')``

    Output shardings:
      - ``Z_x``: ``(B_G, mu_pad)`` at ``P(None, 'x')``
      - ``Z_y``: ``(B_G, mu_pad)`` at ``P(None, 'y')``
      - ``A_y``: ``(B_G, mu_pad)`` at ``P(None, 'y')`` (= ``Z_tile @ chi_mu``)
    """
    bg = int(B_G)
    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"HL-PPM requires a square mesh, got {dict(mesh.shape)}")
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    sh_x = NamedSharding(mesh, P(None, "x"))
    sh_y = NamedSharding(mesh, P(None, "y"))

    def _local(zeta_loc, g0, chi_loc):
        # zeta_loc: (1, mu_pad // P, ng_pad) -> slice (mu_pad // P, B_G)
        z_sl = jax.lax.dynamic_slice_in_dim(zeta_loc, g0, bg, axis=2)[0]
        # Gather across 'y' so axis 0 becomes (mu_pad // px) owned by 'x'.
        z_x_t = jax.lax.all_gather(z_sl, "y", axis=0, tiled=True)
        z_x = jnp.swapaxes(z_x_t, 0, 1)  # (B_G, mu_pad // px), sharded P(None, 'x')
        # Transpose partner swap gives (B_G, mu_pad // py), sharded P(None, 'y').
        z_y = to_transpose_partner(z_x, p)
        # Local matmul + psum over 'x': (B_G, mu/px) @ (mu/px, mu/py) -> (B_G, mu/py) on 'y'.
        a_y = ordered_psum(z_x @ chi_loc[0], "x")
        return z_x, z_y, a_y

    smap = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, ("x", "y"), None), P(), P(None, "x", "y")),
        out_specs=(P(None, "x"), P(None, "y"), P(None, "y")),
        check_vma=False,
    )
    return jax.jit(
        smap,
        in_shardings=(mush, rep, face),
        out_shardings=(sh_x, sh_y, sh_y),
    )


@lru_cache(maxsize=16)
def _get_extract_col_tile_program(mesh: Mesh, B_G: int):
    """Return cached jitted kernel: ``(zeta_q, g0) -> (Z_x, Z_y)`` for column tile ``J``."""
    bg = int(B_G)
    p = int(mesh.shape["x"])
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())
    sh_x = NamedSharding(mesh, P(None, "x"))
    sh_y = NamedSharding(mesh, P(None, "y"))

    def _local(zeta_loc, g0):
        z_sl = jax.lax.dynamic_slice_in_dim(zeta_loc, g0, bg, axis=2)[0]
        z_x_t = jax.lax.all_gather(z_sl, "y", axis=0, tiled=True)
        z_x = jnp.swapaxes(z_x_t, 0, 1)
        z_y = to_transpose_partner(z_x, p)
        return z_x, z_y

    smap = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, ("x", "y"), None), P()),
        out_specs=(P(None, "x"), P(None, "y")),
        check_vma=False,
    )
    return jax.jit(smap, in_shardings=(mush, rep), out_shardings=(sh_x, sh_y))


@lru_cache(maxsize=16)
def _get_accumulate_hl_tile_program(mesh: Mesh, K: int, inv_code: int):
    """Return cached jitted kernel accumulating one G-tile pair ``(I, J)`` onto 2D faces.

    Computes exact G-space ``epsinv - I``, exact f-sum ``Omega^2_{G,G'}``, complex Zhang
    ``wtilde_{G,G'}``, non-negative smooth-tail rational weights onto ``K`` shared poles
    and static invalid/tail weight, and accumulates directly into donated
    ``(R_acc, Wst_acc, pole_wt_acc, stats_acc)`` on ``P(None,'x','y')`` / ``P('x','y')``
    with ZERO collectives inside the ``K``-pole loop.  Evaluates both ``(I, J)`` and
    ``(J, I)`` using their exact respective ``v(q+G)`` and ``|q+G|^2`` so even
    MC-averaged ``G=0`` or truncated Coulomb stays exact while computing ``S_IJ`` once.
    """
    k_int = int(K)
    code_int = int(inv_code)

    rep = NamedSharding(mesh, P())
    sh_x = NamedSharding(mesh, P(None, "x"))
    sh_y = NamedSharding(mesh, P(None, "y"))
    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))

    def _hl_tile_weights(
        I_eps, Omega2, live_mask, w_nodes, log_w_nodes, fallback_omega,
    ):
        abs_I = jnp.abs(I_eps)
        safe_I = live_mask & (abs_I > HL_GPP_IEPS_TOL)
        lam = jnp.where(safe_I, Omega2 / jnp.where(safe_I, I_eps, 1.0), 0.0 + 0.0j)
        abs_lam = jnp.abs(lam)
        re_lam = jnp.real(lam)
        cos_phi = jnp.where(
            abs_lam > HL_GPP_LAMBDA_TOL,
            re_lam / jnp.where(abs_lam > HL_GPP_LAMBDA_TOL, abs_lam, 1.0),
            0.0,
        )
        valid = safe_I & (abs_lam > HL_GPP_LAMBDA_TOL) & (cos_phi > HL_GPP_COS_PHI_TOL)
        wtilde2 = jnp.where(valid, abs_lam / jnp.where(valid, cos_phi, 1.0), 0.0)
        wtilde = jnp.sqrt(jnp.maximum(wtilde2, 0.0))
        invalid = safe_I & (~valid)

        if code_int == 2:
            dyn_mask = valid | invalid
            w_eff = jnp.where(invalid, fallback_omega, wtilde)
            c_st_inv = jnp.zeros_like(w_eff)
        elif code_int == 0:
            dyn_mask = valid
            w_eff = wtilde
            c_st_inv = jnp.zeros_like(w_eff)
        else:
            dyn_mask = valid
            w_eff = wtilde
            c_st_inv = jnp.where(invalid, 1.0, 0.0)

        w0 = w_nodes[0]
        w_last = w_nodes[k_int - 1]
        m_lo = dyn_mask & (w_eff <= w0)
        m_hi = dyn_mask & (w_eff >= w_last)
        m_mid = dyn_mask & (w_eff > w0) & (w_eff < w_last)

        w_safe = jnp.where(m_mid, w_eff, w0)
        lw = jnp.log(jnp.maximum(w_safe, 1.0e-300))
        idx_raw = jnp.searchsorted(log_w_nodes, lw, side="right") - 1
        idx_mid = jnp.clip(idx_raw, 0, k_int - 2).astype(jnp.int32)
        w_a = w_nodes[idx_mid]
        w_b = w_nodes[idx_mid + 1]
        w_m2 = w_safe * w_safe
        a_lo = (w_a * w_a) / (w_a * w_a + w_m2)
        a_hi = (w_b * w_b) / (w_b * w_b + w_m2)
        t_mid = jnp.clip((0.5 - a_lo) / jnp.maximum(a_hi - a_lo, 1.0e-30), 0.0, 1.0)

        w_e2 = w_eff * w_eff
        c0_lo = (2.0 * w_e2) / (w_e2 + w0 * w0)
        cl_hi = (2.0 * w_last * w_last) / (w_e2 + w_last * w_last)

        idx_lo = jnp.where(
            m_mid, idx_mid,
            jnp.where(m_hi, jnp.int32(k_int - 2), jnp.int32(0)),
        )
        wt_lo = jnp.where(m_mid, 1.0 - t_mid, jnp.where(m_lo, c0_lo, 0.0))
        wt_hi = jnp.where(m_mid, t_mid, jnp.where(m_hi, cl_hi, 0.0))
        c_st = c_st_inv + jnp.where(m_hi, 1.0 - cl_hi, 0.0)
        counts = jnp.stack((
            jnp.sum(safe_I, dtype=jnp.int64),
            jnp.sum(valid, dtype=jnp.int64),
            jnp.sum(invalid, dtype=jnp.int64),
        ))
        return idx_lo, wt_lo, wt_hi, c_st, counts

    def _local(
        Z_I_x, Z_I_y, A_I_y,
        Z_J_x, Z_J_y,
        gvecs_I, gvecs_J,
        qG_I, qG_J,
        v_I, v_J,
        live_I, live_J,
        rho_G_box,
        w_nodes, log_w_nodes,
        cell_volume, fallback_omega, is_offdiag,
        R_acc, Wst_acc, pole_wt_acc, stats_acc,
    ):
        # 1. Reconstruct S_IJ = [Z_I chi^mu Z_J^H] via one psum('y') on (B_G, B_G).
        S_IJ = ordered_psum(A_I_y @ jnp.conj(Z_J_y).T, "y")
        S_IJ = jnp.where(is_offdiag, S_IJ, 0.5 * (S_IJ + jnp.conj(S_IJ.T)))
        live_IJ = live_I[:, None] & live_J[None, :]
        I_eps_IJ = jnp.where(live_IJ, -v_I[:, None] * S_IJ, 0.0 + 0.0j)
        Wc0_IJ = jnp.where(live_IJ, -I_eps_IJ * v_J[None, :], 0.0 + 0.0j)

        # 2. Exact G-space f-sum rule plasma frequency squared (Ry^2):
        #    Omega^2_{G,G'}(q) = (16*pi / V_cell) * [(q+G).(q+G') / |q+G|^2] * rho_phys(G - G')
        nx, ny, nz = rho_G_box.shape
        dG = gvecs_I[:, None, :] - gvecs_J[None, :, :]
        rho_diff = rho_G_box[
            jnp.mod(dG[..., 0], nx),
            jnp.mod(dG[..., 1], ny),
            jnp.mod(dG[..., 2], nz),
        ]
        qG_I2 = jnp.sum(qG_I * qG_I, axis=1)
        qG_J2 = jnp.sum(qG_J * qG_J, axis=1)
        inv_qG_I2 = jnp.where(live_I, 1.0 / jnp.where(live_I, qG_I2, 1.0), 0.0)
        inv_qG_J2 = jnp.where(live_J, 1.0 / jnp.where(live_J, qG_J2, 1.0), 0.0)
        dot_qG = qG_I @ qG_J.T
        pref = 16.0 * jnp.pi / cell_volume
        Omega2_IJ = jnp.where(
            live_IJ,
            pref * (dot_qG * inv_qG_I2[:, None]) * rho_diff,
            0.0 + 0.0j,
        )
        idx_lo_IJ, wt_lo_IJ, wt_hi_IJ, c_st_IJ, cnt_IJ = _hl_tile_weights(
            I_eps_IJ, Omega2_IJ, live_IJ, w_nodes, log_w_nodes, fallback_omega,
        )

        # Off-diagonal partner (J, I) with exact (v_J, |q+G_J|^2, rho(G_J - G_I) = conj(rho_diff^T)).
        live_JI = live_IJ.T
        S_JI = jnp.conj(S_IJ.T)
        I_eps_JI = jnp.where(live_JI, -v_J[:, None] * S_JI, 0.0 + 0.0j)
        Wc0_JI = jnp.where(live_JI, -I_eps_JI * v_I[None, :], 0.0 + 0.0j)
        Omega2_JI = jnp.where(
            live_JI,
            pref * (dot_qG.T * inv_qG_J2[:, None]) * jnp.conj(rho_diff.T),
            0.0 + 0.0j,
        )
        idx_lo_JI, wt_lo_JI, wt_hi_JI, c_st_JI, cnt_JI = _hl_tile_weights(
            I_eps_JI, Omega2_JI, live_JI, w_nodes, log_w_nodes, fallback_omega,
        )
        stats_new = stats_acc + cnt_IJ + jnp.where(is_offdiag, cnt_JI, jnp.zeros_like(cnt_JI))

        # 3. Accumulate static matrix Wst_acc += Z_I^H (Wc0_IJ * c_st_IJ) Z_J (+ exact (J,I) partner).
        Z_I_x_H = jnp.conj(Z_I_x).T
        Z_J_x_H = jnp.conj(Z_J_x).T
        M_st_IJ = Wc0_IJ * c_st_IJ
        M_st_JI = Wc0_JI * c_st_JI
        wst_part = Z_I_x_H @ (M_st_IJ @ Z_J_y)
        wst_part = jnp.where(
            is_offdiag,
            wst_part + (Z_J_x_H @ (M_st_JI @ Z_I_y)),
            wst_part,
        )
        Wst_new = Wst_acc + wst_part

        # 4. Loop over K shared poles with O(1) temporary memory and ZERO collectives!
        def _pole_body(p_i, carry):
            R_c, pw_c = carry
            c_p_IJ = jnp.where(idx_lo_IJ == p_i, wt_lo_IJ, 0.0) + jnp.where(
                (idx_lo_IJ + 1) == p_i, wt_hi_IJ, 0.0
            )
            M_p_IJ = (-0.5 * w_nodes[p_i]) * (Wc0_IJ * c_p_IJ)
            c_p_JI = jnp.where(idx_lo_JI == p_i, wt_lo_JI, 0.0) + jnp.where(
                (idx_lo_JI + 1) == p_i, wt_hi_JI, 0.0
            )
            M_p_JI = (-0.5 * w_nodes[p_i]) * (Wc0_JI * c_p_JI)
            r_part = Z_I_x_H @ (M_p_IJ @ Z_J_y)
            r_part = jnp.where(
                is_offdiag,
                r_part + (Z_J_x_H @ (M_p_JI @ Z_I_y)),
                r_part,
            )
            R_c = R_c.at[p_i].add(r_part)
            pw_ij = jnp.sum(jnp.abs(M_p_IJ), dtype=jnp.float64)
            pw_ji = jnp.sum(jnp.abs(M_p_JI), dtype=jnp.float64)
            pw_c = pw_c.at[p_i].add(pw_ij + jnp.where(is_offdiag, pw_ji, 0.0))
            return R_c, pw_c

        R_new, pole_wt_new = jax.lax.fori_loop(0, k_int, _pole_body, (R_acc, pole_wt_acc))
        return R_new, Wst_new, pole_wt_new, stats_new

    in_specs = (
        P(None, "x"), P(None, "y"), P(None, "y"),
        P(None, "x"), P(None, "y"),
        P(), P(),
        P(), P(),
        P(), P(),
        P(), P(),
        P(),
        P(), P(),
        P(), P(), P(),
        P(None, "x", "y"), P("x", "y"), P(), P(),
    )
    out_specs = (P(None, "x", "y"), P("x", "y"), P(), P())
    smap = shard_map(
        _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False,
    )
    in_shardings = (
        sh_x, sh_y, sh_y,
        sh_x, sh_y,
        rep, rep,
        rep, rep,
        rep, rep,
        rep, rep,
        rep,
        rep, rep,
        rep, rep, rep,
        sh_r, sh_w, rep, rep,
    )
    out_shardings = (sh_r, sh_w, rep, rep)
    return jax.jit(
        smap,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        donate_argnums=(19, 20, 21, 22),
    )


@lru_cache(maxsize=8)
def _get_finalize_1q_program(mesh: Mesh):
    """Cached jitted program: Hermitianize ``(R_q, Wst_q)`` and zero inactive mu slots."""
    import distrib_la as dla

    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())

    @partial(jax.jit, in_shardings=(sh_r, sh_w, rep), out_shardings=(sh_r, sh_w))
    def _fin(R_q, Wst_q, mask_1d):
        R_h = dla.hermitian_part(R_q)
        W_h = dla.hermitian_part(Wst_q[None])[0]
        m2 = mask_1d[:, None] & mask_1d[None, :]
        R_h = jnp.where(m2[None, :, :], R_h, jnp.zeros((), dtype=R_h.dtype))
        W_h = jnp.where(m2, W_h, jnp.zeros((), dtype=W_h.dtype))
        return R_h, W_h

    return _fin


@lru_cache(maxsize=16)
def _get_pad_filter_zeta_program(mesh: Mesh, n_pad: int):
    """Cached jitted gather+zero-pad of active G columns on ``P(None, ('x','y'), None)``."""
    del n_pad
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    def _local(z_loc, slots, active_mask_g):
        z_p = jnp.pad(z_loc, ((0, 0), (0, 0), (0, 1)))
        gathered = jnp.take(z_p, slots, axis=2)
        return jnp.where(active_mask_g[None, None, :], gathered, jnp.zeros((), dtype=gathered.dtype))

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, ("x", "y"), None), P(), P()),
        out_specs=P(None, ("x", "y"), None),
        check_vma=False,
    )
    return jax.jit(smap, in_shardings=(mush, rep, rep), out_shardings=mush)


@lru_cache(maxsize=8)
def _get_theta_even_zeta_program(mesh: Mesh):
    """Apply ``0.5 * (Z + conj(Z[..., partner_slots]) * phase)`` on ``P(None,('x','y'),None)``."""
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    def _local(z_loc, partner_slots, phases):
        z_p = jnp.pad(z_loc, ((0, 0), (0, 0), (0, 1)))
        theta_z = jnp.conj(jnp.take(z_p, partner_slots, axis=2)) * phases[None, None, :]
        return 0.5 * (z_loc + theta_z)

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, ("x", "y"), None), P(), P()),
        out_specs=P(None, ("x", "y"), None),
        check_vma=False,
    )
    return jax.jit(smap, in_shardings=(mush, rep, rep), out_shardings=mush)


@lru_cache(maxsize=16)
def _get_zero_1q_acc_program(mesh: Mesh, K: int, mu_pad: int):
    """Allocate zeroed 1-q ``(R_acc, Wst_acc)`` on 2D square-mesh faces."""
    k_int, mp = int(K), int(mu_pad)
    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))

    @partial(jax.jit, out_shardings=(sh_r, sh_w))
    def _zeros():
        return (
            jnp.zeros((k_int, mp, mp), dtype=jnp.complex128),
            jnp.zeros((mp, mp), dtype=jnp.complex128),
        )

    return _zeros


def _maybe_project_theta_even_zeta_1q(
    zeta_1q: jax.Array,
    *,
    q_frac: np.ndarray,
    gvecs_q: np.ndarray,
    sym,
    mesh_xy: Mesh,
) -> jax.Array:
    """Apply Theta-even projection ``0.5 * (Z + Theta Z)`` at TRS self-negative q (e.g. Gamma).

    At self-negative ``q`` (``2*q = G_2q`` integer) with ``sym.trs_allowed``, ``V_q`` is
    stored in the Theta-even subspace, so ``Z_q`` must use the matching Theta-even leg
    (``docs/theory/bgw_epsmat_export.md`` section 1) so ``Z^H v Z == V_q``.
    """
    if sym is None or not bool(getattr(sym, "trs_allowed", False)):
        return zeta_1q
    two_q = 2.0 * np.asarray(q_frac, dtype=np.float64)
    g2q = np.rint(two_q).astype(np.int64)
    if not np.allclose(two_q, g2q, atol=1.0e-7, rtol=0.0):
        return zeta_1q
    # Only apply directly at q where 2q == 0 (Gamma) or pure G-inversion with trivial phase;
    # for general non-zero 2q zone boundary, G' = -G - 2q has zero phase when centroids are
    # indexed with the stored G-flat phase baked in (ZetaLoader / ZetaG conventions).
    ng = int(gvecs_q.shape[0])
    if ng == 0:
        return zeta_1q
    gv = np.asarray(gvecs_q, dtype=np.int64)
    partner_gv = -gv - g2q[None, :]
    # Exact fast dictionary/key lookup matching epsmat_export.zeta_slots.
    lo = np.minimum(gv.min(axis=0), partner_gv.min(axis=0))
    hi = np.maximum(gv.max(axis=0), partner_gv.max(axis=0))
    span = hi - lo + 1

    def _key(a):
        d = a - lo[None, :]
        return (d[:, 0] * span[1] + d[:, 1]) * span[2] + d[:, 2]

    ks = _key(gv)
    order = np.argsort(ks)
    km = _key(partner_gv)
    pos = np.clip(np.searchsorted(ks[order], km), 0, ng - 1)
    found = ks[order][pos] == km
    if not bool(np.all(found)):
        # Sphere is not strictly Theta-closed; leave untouched rather than dropping columns.
        return zeta_1q
    slots = order[pos].astype(np.int32)
    phases = np.ones(ng, dtype=np.complex128)
    rep = NamedSharding(mesh_xy, P())
    return _get_theta_even_zeta_program(mesh_xy)(
        zeta_1q,
        device_put_process_local(slots, rep),
        device_put_process_local(phases, rep),
    )


def project_hl_ppm_1q_tiled(
    *,
    V_1q: jax.Array,
    Wc0_1q: jax.Array,
    zeta_1q: jax.Array,
    gvecs_q: np.ndarray,
    q_frac: np.ndarray,
    bvec: np.ndarray,
    v_q: np.ndarray,
    rho_G_box: jax.Array,
    cell_volume: float,
    w_nodes_ry: np.ndarray,
    mesh_xy: Mesh,
    eigh_op,
    mu_active_mask: np.ndarray,
    invalid_mode: str = "static_limit",
    fallback_omega: float = 2.0,
    v_rcond: float = HL_PPM_V_RCOND,
    g_tile_size: int | None = None,
) -> tuple[jax.Array, jax.Array, np.ndarray, np.ndarray]:
    """Project one q-point's G-space f-sum-rule HL-PPM onto ``K`` shared ISDF poles + ``W_st``.

    Parameters
    ----------
    V_1q, Wc0_1q : ``(1, mu_pad, mu_pad)`` complex128 faces at ``P(None, 'x', 'y')``
    zeta_1q : ``(1, mu_pad, ng_active)`` complex128 at ``P(None, ('x','y'), None)``
        Already in the same centroid order (packed ``mu_basis``) as ``V_1q`` / ``Wc0_1q``.
    gvecs_q : ``(ng_active, 3)`` int32 Miller indices
    q_frac : ``(3,)`` float64 fractional q-vector
    bvec : ``(3, 3)`` float64 reciprocal lattice vectors (rows, bohr^-1)
    v_q : ``(ng_active,)`` float64 LORRAX ``v(q+G)/V_cell`` (Ry), zero at ``q+G=0``
    rho_G_box : ``(nx, ny, nz)`` complex128 replicated ``rho_phys(G)`` with ``rho_phys(0)=N_e``
    w_nodes_ry : ``(K,)`` float64 ascending positive shared poles (Ry)

    Returns
    -------
    R_1q : ``(K, mu_pad, mu_pad)`` complex128 at ``P(None, 'x', 'y')`` (Hermitian)
    Wst_1q : ``(mu_pad, mu_pad)`` complex128 at ``P('x', 'y')`` (Hermitian)
    pole_wt : ``(K,)`` float64 host spectral-weight proxy per pole
    stats : ``(3,)`` int64 host ``[n_total, n_valid, n_invalid]``
    """
    from gw.epsmat_export import coulomb_whitener, response, whitened_correlation

    rep = NamedSharding(mesh_xy, P())
    K = int(len(w_nodes_ry))
    mu_pad = int(V_1q.shape[1])
    ng_act = int(gvecs_q.shape[0])
    inv_code = invalid_mode_code(invalid_mode)

    # 1. Recover chi^mu(q) = V^+ Wc0 V^+ = B K B^H on 2D square-mesh face.
    B_whit, _ = coulomb_whitener(V_1q, rcond=float(v_rcond), plan=eigh_op)
    K_w = whitened_correlation(Wc0_1q, B_whit, mesh=mesh_xy)
    chi_mu = response(B_whit, K_w, mesh=mesh_xy)
    for _tmp in (B_whit, K_w):
        if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
            _tmp.delete()
    del B_whit, K_w

    # 2. Pad G axis to a multiple of fixed tile width B_G so one compiled kernel serves all tiles.
    B_G = int(
        choose_g_tile_size(ng_act, mu_pad, mesh_xy)
        if g_tile_size is None else g_tile_size
    )
    n_tiles = max(1, (ng_act + B_G - 1) // B_G)
    ng_pad = n_tiles * B_G

    gvecs_pad = np.zeros((ng_pad, 3), dtype=np.int32)
    gvecs_pad[:ng_act] = np.asarray(gvecs_q, dtype=np.int32)
    q_f = np.asarray(q_frac, dtype=np.float64).reshape(3)
    bmat = np.asarray(bvec, dtype=np.float64).reshape(3, 3)
    qG_pad = np.zeros((ng_pad, 3), dtype=np.float64)
    qG_pad[:ng_act] = (q_f[None, :] + gvecs_pad[:ng_act]) @ bmat
    qG2_pad = np.sum(qG_pad * qG_pad, axis=1)
    v_pad = np.zeros(ng_pad, dtype=np.float64)
    v_pad[:ng_act] = np.asarray(v_q, dtype=np.float64)
    live_pad = np.zeros(ng_pad, dtype=bool)
    live_pad[:ng_act] = (qG2_pad[:ng_act] > 1.0e-12) & (v_pad[:ng_act] > 0.0)

    # Pad zeta_1q along axis 2 from ng_act -> ng_pad cleanly on P(None, ('x','y'), None).
    if ng_pad != int(zeta_1q.shape[2]):
        slots_pad = np.full(ng_pad, int(zeta_1q.shape[2]), dtype=np.int32)
        slots_pad[:ng_act] = np.arange(ng_act, dtype=np.int32)
        mask_g_pad = np.zeros(ng_pad, dtype=bool)
        mask_g_pad[:ng_act] = True
        zeta_work = _get_pad_filter_zeta_program(mesh_xy, ng_pad)(
            zeta_1q,
            device_put_process_local(slots_pad, rep),
            device_put_process_local(mask_g_pad, rep),
        )
        owns_zeta_work = True
    else:
        zeta_work = zeta_1q
        owns_zeta_work = False

    w_nodes_dev = device_put_process_local(np.ascontiguousarray(w_nodes_ry, dtype=np.float64), rep)
    log_w_dev = device_put_process_local(
        np.ascontiguousarray(np.log(w_nodes_ry), dtype=np.float64), rep
    )
    vol_dev = device_put_process_local_cached(np.float64(cell_volume), rep)
    fb_dev = device_put_process_local_cached(np.float64(fallback_omega), rep)
    flag_false = device_put_process_local_cached(np.bool_(False), rep)
    flag_true = device_put_process_local_cached(np.bool_(True), rep)

    extract_row = _get_extract_g_tile_program(mesh_xy, B_G)
    extract_col = _get_extract_col_tile_program(mesh_xy, B_G)
    accum_pair = _get_accumulate_hl_tile_program(mesh_xy, K, inv_code)

    R_acc, Wst_acc = _get_zero_1q_acc_program(mesh_xy, K, mu_pad)()
    pole_wt_acc = device_put_process_local(np.zeros(K, dtype=np.float64), rep)
    stats_acc = device_put_process_local(np.zeros(3, dtype=np.int64), rep)

    try:
        for i_tile in range(n_tiles):
            gi0 = i_tile * B_G
            gi1 = gi0 + B_G
            gi0_dev = device_put_process_local_cached(np.int32(gi0), rep)
            Z_I_x, Z_I_y, A_I_y = extract_row(zeta_work, gi0_dev, chi_mu)
            gv_I_d = device_put_process_local(gvecs_pad[gi0:gi1], rep)
            qG_I_d = device_put_process_local(qG_pad[gi0:gi1], rep)
            v_I_d = device_put_process_local(v_pad[gi0:gi1], rep)
            live_I_d = device_put_process_local(live_pad[gi0:gi1], rep)
            try:
                for j_tile in range(i_tile, n_tiles):
                    gj0 = j_tile * B_G
                    gj1 = gj0 + B_G
                    if j_tile == i_tile:
                        Z_J_x, Z_J_y = Z_I_x, Z_I_y
                        gv_J_d, qG_J_d, v_J_d, live_J_d = gv_I_d, qG_I_d, v_I_d, live_I_d
                        off_flag = flag_false
                    else:
                        gj0_dev = device_put_process_local_cached(np.int32(gj0), rep)
                        Z_J_x, Z_J_y = extract_col(zeta_work, gj0_dev)
                        gv_J_d = device_put_process_local(gvecs_pad[gj0:gj1], rep)
                        qG_J_d = device_put_process_local(qG_pad[gj0:gj1], rep)
                        v_J_d = device_put_process_local(v_pad[gj0:gj1], rep)
                        live_J_d = device_put_process_local(live_pad[gj0:gj1], rep)
                        off_flag = flag_true
                    try:
                        R_acc, Wst_acc, pole_wt_acc, stats_acc = accum_pair(
                            Z_I_x, Z_I_y, A_I_y,
                            Z_J_x, Z_J_y,
                            gv_I_d, gv_J_d,
                            qG_I_d, qG_J_d,
                            v_I_d, v_J_d,
                            live_I_d, live_J_d,
                            rho_G_box,
                            w_nodes_dev, log_w_dev,
                            vol_dev, fb_dev, off_flag,
                            R_acc, Wst_acc, pole_wt_acc, stats_acc,
                        )
                    finally:
                        if j_tile != i_tile:
                            for _tmp in (Z_J_x, Z_J_y):
                                if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                    _tmp.delete()
                            del Z_J_x, Z_J_y, gv_J_d, qG_J_d, v_J_d, live_J_d
            finally:
                for _tmp in (Z_I_x, Z_I_y, A_I_y):
                    if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                        _tmp.delete()
                del Z_I_x, Z_I_y, A_I_y, gv_I_d, qG_I_d, v_I_d, live_I_d

        mask_dev = device_put_process_local(np.asarray(mu_active_mask, dtype=bool), rep)
        R_fin, Wst_fin = _get_finalize_1q_program(mesh_xy)(R_acc, Wst_acc, mask_dev)
        pole_wt_np, stats_np = jax.device_get((pole_wt_acc, stats_acc))
        return (
            R_fin,
            Wst_fin,
            np.asarray(pole_wt_np, dtype=np.float64),
            np.asarray(stats_np, dtype=np.int64),
        )
    finally:
        if owns_zeta_work and isinstance(zeta_work, jax.Array) and not zeta_work.is_deleted():
            zeta_work.delete()
        if isinstance(chi_mu, jax.Array) and not chi_mu.is_deleted():
            chi_mu.delete()


# ---------------------------------------------------------------------------
# High-level builder: streams 1 q at a time from ZetaG or ZetaLoader -> PPMBuildResult
# ---------------------------------------------------------------------------

def _open_hl_zeta_reader(zeta_source, *, meta, mesh_xy):
    """Return ``(ctx_manager, is_live_zeta_g)`` for either live ``ZetaG`` or ``zeta_q.h5`` path."""
    if zeta_source is None:
        raise ValueError(
            "GATE hl_ppm_requires_zeta: compute_mode = hl_ppm requires zeta_q(G) to evaluate "
            "the G-space f-sum rule and project into ISDF, but no live ZetaG or zeta_q.h5 was "
            "found (e.g. restart = true without zeta_q.h5).\n"
            "  fix: run with restart = false (works without write_zeta = true) or write_zeta = true."
        )
    if hasattr(zeta_source, "materialize_1q_zeta"):
        return contextlib.nullcontext(zeta_source), True
    from file_io.isdf_header import off_box_lattice
    from file_io.restart_bundle import open_zeta as ZetaLoader
    lat = off_box_lattice(meta.mu_basis.lattice, meta.fft_grid)
    return ZetaLoader(str(zeta_source), mesh=mesh_xy, centroid_lattice=lat), False


def _read_1q_op_row(
    op,
    v_source,
    iq: int,
    *,
    target_op,
    target_on_wedge: bool,
    target_full_rows: np.ndarray,
    mesh_xy: Mesh,
) -> tuple[jax.Array, bool]:
    """Read one q-slice ``(1, mu_pad, mu_pad)`` from any ``QirrOperator`` (device, host, or disk).

    Streams strictly 1 q-point at a time without unfolding all-q onto GPU, supporting
    resident ``jax.Array``, ``QHostSpill``, ``QDiskSpill``, and lazy ``DiskVStaticSource``.
    """
    owns_raw = not bool(v_source.is_resident)
    if op.same_wedge(target_op):
        row = v_source.read_1q(int(iq), mesh_xy)
        return row, owns_raw
    if target_on_wedge and op.is_whole_zone():
        row = v_source.read_1q(int(target_full_rows[int(iq)]), mesh_xy)
        return row, owns_raw
    if (not target_on_wedge) and (not op.is_whole_zone()):
        from gw.screening import _unfold_1q_packed_row
        p_idx = int(op.irr_idx[int(iq)])
        row_p = v_source.read_1q(p_idx, mesh_xy)
        unfolded = _unfold_1q_packed_row(op, row_p, int(iq), p_idx, mesh_xy=mesh_xy)
        if owns_raw and unfolded is not row_p and isinstance(row_p, jax.Array) and not row_p.is_deleted():
            row_p.delete()
        return unfolded, True
    raise ValueError(
        "build_hl_ppm_poles: V_q and W_static_q live on incompatible q-wedges."
    )


def _should_stage_shared_poles_on_host(
    *, n_poles: int, n_q: int, mu_pad: int, mesh_xy: Mesh, w0_is_staged: bool,
) -> bool:
    """True when storing ``(K, n_q, mu_pad, mu_pad)`` resident on device would risk HBM OOM."""
    if w0_is_staged:
        return True
    ranks = max(1, int(mesh_xy.devices.size))
    is_accel = any(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices)
    if not is_accel:
        return False
    from common.gpu_utils import shared_device_room
    room = int(shared_device_room("hl_ppm shared poles"))
    if room <= 0:
        return True
    total_bytes = float(n_poles + 1) * float(n_q) * float(mu_pad * mu_pad * 16) / float(ranks)
    return total_bytes > 0.30 * float(room)


def build_hl_ppm_poles(
    *,
    V_q,
    W_static_q,
    zeta_source,
    wfn,
    sym,
    meta,
    config,
    mesh_xy: Mesh,
    V_q_scr=None,
    rho_G_box: jax.Array | None = None,
    occupation_state=None,
    U_qp=None,
    n_poles: int = HL_PPM_DEFAULT_N_POLES,
    v_rcond: float = HL_PPM_V_RCOND,
    print_fn=print,
    consume_static: bool = False,
):
    """Build true G-space f-sum-rule HL-PPM shared poles in ISDF space -> :class:`PPMBuildResult`.

    Streams strictly 1 IBZ q-point at a time using bounded ``B_G x B_G`` G-space tiles.
    Returns a :class:`gw.ppm_sigma.PPMBuildResult` carrying ``shared_omega_ry``,
    ``shared_B_poles``, ``shared_W_static_q``, ``shared_pole_live``, and ``q_wedge``
    ready for :func:`gw.ppm_sigma.compute_sigma_c_ppm_omega_grid`.
    """
    from common.q_sweep import allocate_q_spill_output
    from gw.cohsex_sigma import interaction_operator
    from gw.compute_vcoul import compute_v_q_per_G
    from gw.epsmat_export import eigh_plan
    from gw.gw_init_vcoul import resolve_screened_coulomb_cutoff
    from gw.ppm_sigma import PPMBuildResult
    from gw.v_q_g_flat import v_head_fn_in_V
    from vcoul import CoulombGeometry

    with timing.section("hl_ppm.build"):
        # 1. Resolve W0 and V operators on the shared q-wedge (IBZ when available!).
        W0_op = interaction_operator(W_static_q)
        V_bare_op = interaction_operator(V_q)
        bare_ry, scr_ry, split_v_scr = resolve_screened_coulomb_cutoff(config, wfn)
        V_use_op = interaction_operator(V_q_scr) if (split_v_scr and V_q_scr is not None) else V_bare_op

        on_wedge = not W0_op.is_whole_zone()
        if on_wedge:
            W0_aligned = W0_op.values
            q_wedge = dataclasses.replace(W0_op, values=None, load=None)
            q_frac_list = np.asarray(W0_op.q_irr_frac, dtype=np.float64)
            q_full_rows = np.asarray(W0_op.full_rows, dtype=np.int64)
            q_stars = np.asarray(W0_op.star_sizes(), dtype=np.int64)
        else:
            W0_aligned = W0_op.values
            q_wedge = None
            from symmetry_maps import bgw_integer_q_to_fractional
            q_frac_list = bgw_integer_q_to_fractional(
                sym.kvecs_asints, np.asarray(meta.kgrid, dtype=np.int64),
            )
            q_full_rows = np.arange(len(q_frac_list), dtype=np.int64)
            q_stars = np.ones(len(q_frac_list), dtype=np.int64)

        from gw.v_source import VSource
        v_bare_src = VSource.of(V_bare_op.values)
        v_use_src = v_bare_src if V_use_op is V_bare_op else VSource.of(V_use_op.values)
        w0_src = VSource.of(W0_aligned)

        n_q = int(W0_aligned.shape[0])
        mu_pad = int(W0_aligned.shape[1])
        mu_basis = getattr(meta, "mu_basis", None)
        if getattr(meta, "mu_active_mask", None) is not None:
            mu_active_mask = np.asarray(meta.mu_active_mask, dtype=bool)
        elif mu_basis is not None and getattr(mu_basis, "active_mask", None) is not None:
            mu_active_mask = np.asarray(mu_basis.active_mask, dtype=bool)
        else:
            mu_active_mask = np.arange(mu_pad) < int(meta.n_rmu)

        # 2. Valence density rho_phys(G) on FFT box (rho_phys(0) = N_e).
        with timing.section("hl_ppm.rho_G"):
            if rho_G_box is None:
                rho_G_box = compute_valence_rho_G_box(
                    wfn, sym, meta, mesh_xy,
                    config=config, occupation_state=occupation_state, U_qp=U_qp,
                )
            ne_from_rho = float(np.real(jax.device_get(rho_G_box[0, 0, 0])))

        # 3. Shared real pole nodes scaled to bulk plasma frequency.
        num_electrons = float(getattr(wfn, "num_electrons", ne_from_rho))
        cell_volume = float(meta.cell_volume)
        w_nodes_ry = default_hl_pole_nodes_ry(num_electrons, cell_volume, n_poles=int(n_poles))
        K = int(len(w_nodes_ry))
        invalid_mode = str(getattr(getattr(config, "ppm", None), "invalid_mode", "static_limit"))
        fallback_omega = float(getattr(getattr(config, "ppm", None), "fallback_omega", 2.0))

        # 4. Coulomb geometry & head-slot v(q+G) matching V_q / V_q_scr.
        geom = CoulombGeometry.from_wfn(wfn)
        sys_dim = int(getattr(meta, "sys_dim", getattr(config, "sys_dim", 3)))
        mc_avg = bool(getattr(getattr(config, "head", None), "mc_average_vcoul_body", False))
        head_fn = v_head_fn_in_V(
            mc_average_vcoul_body=mc_avg,
            sys_dim=sys_dim,
            kgrid=tuple(int(x) for x in meta.kgrid),
            bvec=geom.bvec,
            cell_volume=geom.cell_volume,
        )
        ecut_hl_ry = float(scr_ry if split_v_scr else bare_ry)
        eigh_op = eigh_plan(mesh_xy, mu_pad)

        w0_is_staged = bool(is_host_spill(W0_aligned))
        stage_poles = _should_stage_shared_poles_on_host(
            n_poles=K, n_q=n_q, mu_pad=mu_pad, mesh_xy=mesh_xy, w0_is_staged=w0_is_staged,
        )
        face_sh = NamedSharding(mesh_xy, P(None, "x", "y"))

        R_spills = None
        Wst_spill = None
        R_list_res: list[jax.Array] = []
        Wst_list_res: list[jax.Array] = []
        if stage_poles:
            ranks = max(1, int(mesh_xy.devices.size))
            one_pole_qm = float(n_q) * float(mu_pad * mu_pad * 16) / float(ranks)
            R_spills = [
                allocate_q_spill_output(
                    (n_q, mu_pad, mu_pad), np.complex128, face_sh,
                    qm_bytes=(K + 1) * one_pole_qm,
                    source_hint=(W0_aligned, getattr(meta, "tmp_dir", None)),
                    tag=f"hl_ppm_r_{p_i}",
                )
                for p_i in range(K)
            ]
            Wst_spill = allocate_q_spill_output(
                (n_q, mu_pad, mu_pad), np.complex128, face_sh,
                qm_bytes=(K + 1) * one_pole_qm,
                source_hint=(W0_aligned, getattr(meta, "tmp_dir", None)),
                tag="hl_ppm_wst",
            )

        zeta_ctx, is_live_zeta_g = _open_hl_zeta_reader(zeta_source, meta=meta, mesh_xy=mesh_xy)
        pole_wt_total = np.zeros(K, dtype=np.float64)
        stats_total = np.zeros(3, dtype=np.int64)

        try:
            with contextlib.ExitStack() as _io_stack:
                z_reader = _io_stack.enter_context(zeta_ctx)
                _io_stack.enter_context(v_bare_src.open_session())
                if v_use_src is not v_bare_src:
                    _io_stack.enter_context(v_use_src.open_session())
                _io_stack.enter_context(w0_src.open_session())
                # Determine how stored q indices in z_reader map to W0's n_q rows.
                n_q_zeta = int(z_reader.store.Q) if is_live_zeta_g else int(z_reader.n_q_on_disk)
                if n_q_zeta == n_q:
                    zeta_q_rows = np.arange(n_q, dtype=np.int64)
                elif n_q_zeta == int(meta.nk_tot):
                    zeta_q_rows = q_full_rows
                else:
                    raise ValueError(
                        f"GATE hl_ppm_zeta_q_mismatch: zeta stores {n_q_zeta} q rows, "
                        f"expected {n_q} (wedge) or {int(meta.nk_tot)} (full BZ)."
                    )

                # Inspect max active G count across all q so one B_G compiles once for the whole run.
                q_gvecs_all: list[np.ndarray] = []
                q_slots_all: list[np.ndarray] = []
                q_v_all: list[np.ndarray] = []
                max_ng_act = 1
                for iq in range(n_q):
                    zq = int(zeta_q_rows[iq])
                    if is_live_zeta_g:
                        ngk_q = int(z_reader.ngk_per_q[zq])
                        gv_raw = np.asarray(z_reader.gvec_components[zq, :, :ngk_q].T, dtype=np.int32)
                    else:
                        ngk_q = int(z_reader.ngk_valid(q=[zq])[0])
                        gv_raw = np.asarray(z_reader.gvecs(q=[zq])[0, :ngk_q], dtype=np.int32)
                    q_f = q_frac_list[iq]
                    qG = (q_f[None, :] + gv_raw) @ geom.bvec
                    qG2 = np.sum(qG * qG, axis=1)
                    keep_g = qG2 <= (ecut_hl_ry + 1.0e-10)
                    slots_q = np.flatnonzero(keep_g).astype(np.int32)
                    gv_act = gv_raw[slots_q]
                    v_act = compute_v_q_per_G(
                        q_f[None],
                        gv_act.T[None],
                        bvec=geom.bvec,
                        cell_volume=geom.cell_volume,
                        sys_dim=sys_dim,
                        vcoul_cutoff_ry=ecut_hl_ry,
                        bdot=geom.bdot,
                        v_head_fn=head_fn,
                    )[0]
                    q_gvecs_all.append(gv_act)
                    q_slots_all.append(slots_q)
                    q_v_all.append(np.asarray(v_act, dtype=np.float64))
                    max_ng_act = max(max_ng_act, int(gv_act.shape[0]))

                B_G = choose_g_tile_size(max_ng_act, mu_pad, mesh_xy)
                log.info(
                    f"  HL-PPM (G-space f-sum -> ISDF): n_q={n_q} "
                    f"({'IBZ wedge' if on_wedge else 'full BZ'}), K={K} shared poles "
                    f"[{w_nodes_ry[0]:.3f}..{w_nodes_ry[-1]:.2f}] Ry, "
                    f"max_N_G={max_ng_act}, G-tile={B_G}, ecut={ecut_hl_ry:.2f} Ry, "
                    f"N_e={ne_from_rho:.4f}, staged={stage_poles}"
                )

                rep = NamedSharding(mesh_xy, P())
                need_pack_disk_zeta = (
                    (not is_live_zeta_g)
                    and mu_basis is not None
                    and not getattr(mu_basis, "is_identity", False)
                )
                for iq in range(n_q):
                    zq = int(zeta_q_rows[iq])
                    V_use_1q, owns_v_use = _read_1q_op_row(
                        V_use_op, v_use_src, iq,
                        target_op=W0_op, target_on_wedge=on_wedge,
                        target_full_rows=q_full_rows, mesh_xy=mesh_xy,
                    )
                    if split_v_scr and V_use_op is not V_bare_op:
                        V_bare_1q, owns_v_bare = _read_1q_op_row(
                            V_bare_op, v_bare_src, iq,
                            target_op=W0_op, target_on_wedge=on_wedge,
                            target_full_rows=q_full_rows, mesh_xy=mesh_xy,
                        )
                    else:
                        V_bare_1q, owns_v_bare = V_use_1q, False
                    W0_1q, owns_w0 = _read_1q_op_row(
                        W0_op, w0_src, iq,
                        target_op=W0_op, target_on_wedge=on_wedge,
                        target_full_rows=q_full_rows, mesh_xy=mesh_xy,
                    )
                    Wc0_1q = W0_1q - V_bare_1q
                    if owns_w0 and isinstance(W0_1q, jax.Array) and not W0_1q.is_deleted():
                        W0_1q.delete()
                    if owns_v_bare and isinstance(V_bare_1q, jax.Array) and not V_bare_1q.is_deleted():
                        V_bare_1q.delete()
                    del W0_1q, V_bare_1q

                    zeta_full_q = None
                    zeta_act_q = None
                    R_1q = None
                    Wst_1q = None
                    try:
                        if is_live_zeta_g:
                            zeta_full_q = z_reader.materialize_1q_zeta(zq)
                        else:
                            zeta_raw = z_reader.read_zeta_G_slab(
                                q_offset=zq, q_count=1, mu_offset=0, mu_count=mu_pad,
                                mesh=mesh_xy,
                            )
                            if need_pack_disk_zeta:
                                zeta_full_q = mu_basis.pack_axis(
                                    zeta_raw, 1, spec=P(None, ("x", "y"), None), consume=True,
                                )
                            else:
                                zeta_full_q = zeta_raw
                            del zeta_raw

                        slots_q = q_slots_all[iq]
                        ng_act = int(slots_q.size)
                        if ng_act == int(zeta_full_q.shape[2]) and np.array_equal(
                            slots_q, np.arange(ng_act, dtype=np.int32)
                        ):
                            zeta_act_q = zeta_full_q
                            zeta_full_q = None
                        else:
                            mask_g = np.ones(ng_act, dtype=bool)
                            zeta_act_q = _get_pad_filter_zeta_program(mesh_xy, ng_act)(
                                zeta_full_q,
                                device_put_process_local(slots_q, rep),
                                device_put_process_local(mask_g, rep),
                            )
                            if isinstance(zeta_full_q, jax.Array) and not zeta_full_q.is_deleted():
                                zeta_full_q.delete()
                            zeta_full_q = None

                        # Match V_q's Theta-even symmetry at TRS self-negative q (e.g. Gamma).
                        zeta_sym_q = _maybe_project_theta_even_zeta_1q(
                            zeta_act_q,
                            q_frac=q_frac_list[iq],
                            gvecs_q=q_gvecs_all[iq],
                            sym=sym,
                            mesh_xy=mesh_xy,
                        )
                        if zeta_sym_q is not zeta_act_q:
                            if isinstance(zeta_act_q, jax.Array) and not zeta_act_q.is_deleted():
                                zeta_act_q.delete()
                            zeta_act_q = zeta_sym_q

                        R_1q, Wst_1q, pw_q, st_q = project_hl_ppm_1q_tiled(
                            V_1q=V_use_1q,
                            Wc0_1q=Wc0_1q,
                            zeta_1q=zeta_act_q,
                            gvecs_q=q_gvecs_all[iq],
                            q_frac=q_frac_list[iq],
                            bvec=geom.bvec,
                            v_q=q_v_all[iq],
                            rho_G_box=rho_G_box,
                            cell_volume=cell_volume,
                            w_nodes_ry=w_nodes_ry,
                            mesh_xy=mesh_xy,
                            eigh_op=eigh_op,
                            mu_active_mask=mu_active_mask,
                            invalid_mode=invalid_mode,
                            fallback_omega=fallback_omega,
                            v_rcond=v_rcond,
                            g_tile_size=B_G,
                        )
                        pole_wt_total += pw_q * float(q_stars[iq])
                        stats_total += st_q * int(q_stars[iq])

                        if stage_poles:
                            for p_i in range(K):
                                write_q_host_slice(R_spills[p_i], iq, R_1q[p_i : p_i + 1], delete=False)
                            write_q_host_slice(Wst_spill, iq, Wst_1q[None], delete=True)
                            if isinstance(R_1q, jax.Array) and not R_1q.is_deleted():
                                R_1q.delete()
                            R_1q = Wst_1q = None
                        else:
                            R_list_res.append(R_1q)
                            Wst_list_res.append(Wst_1q)
                            R_1q = Wst_1q = None
                    finally:
                        for _tmp in (zeta_full_q, zeta_act_q, Wc0_1q, R_1q, Wst_1q):
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
                        if owns_v_use and isinstance(V_use_1q, jax.Array) and not V_use_1q.is_deleted():
                            V_use_1q.delete()
                        if consume_static and is_host_spill(W0_aligned) and not is_disk_spill(W0_aligned):
                            if hasattr(W0_aligned, "release_q_slice"):
                                W0_aligned.release_q_slice(iq)

            if stage_poles:
                for sp in R_spills:
                    if is_disk_spill(sp):
                        sp.flush(agree=True)
                if is_disk_spill(Wst_spill):
                    Wst_spill.flush(agree=True)
                shared_B_poles = R_spills
                shared_W_static_q = Wst_spill
            else:
                sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
                shared_B_poles = jax.lax.with_sharding_constraint(
                    jnp.stack(R_list_res, axis=1), sh_4d,
                )
                shared_W_static_q = jax.lax.with_sharding_constraint(
                    jnp.stack(Wst_list_res, axis=0), face_sh,
                )
                for _arr in R_list_res:
                    if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                        _arr.delete()
                for _arr in Wst_list_res:
                    if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                        _arr.delete()
                R_list_res.clear()
                Wst_list_res.clear()

            n_tot, n_val, n_inv = (int(stats_total[0]), int(stats_total[1]), int(stats_total[2]))
            unfulfilled = float(n_inv) / float(max(n_tot, 1))
            pole_live = pole_wt_total > 0.0
            n_live = int(np.count_nonzero(pole_live))
            log.info(
                f"  HL-PPM G-space modes: valid={n_val}/{n_tot} ({100.0 * n_val / max(n_tot, 1):.1f}%), "
                f"invalid={n_inv} ({100.0 * unfulfilled:.1f}%, policy={invalid_mode}), "
                f"live shared poles={n_live}/{K}"
            )
            wp_bulk = math.sqrt(16.0 * math.pi * max(num_electrons, 1e-12) / max(cell_volume, 1e-12))
            return PPMBuildResult(
                omega_p=float(wp_bulk),
                Wc0_q=None,
                B_q=None,
                Omega_q=None,
                valid_mask_q=None,
                unfulfilled_fraction=unfulfilled,
                n_nodes_static=0,
                q_wedge=q_wedge,
                fallback_omega=fallback_omega,
                host_staged=bool(stage_poles),
                shared_omega_ry=w_nodes_ry,
                shared_B_poles=shared_B_poles,
                shared_W_static_q=shared_W_static_q,
                shared_pole_live=pole_live,
                fit_protocol="hl_gspace_fsum_shared_poles",
            )
        except BaseException:
            if R_spills is not None:
                for sp in R_spills:
                    release_host_spill(sp)
            if Wst_spill is not None:
                release_host_spill(Wst_spill)
            for _arr in R_list_res:
                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                    _arr.delete()
            for _arr in Wst_list_res:
                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                    _arr.delete()
            raise
