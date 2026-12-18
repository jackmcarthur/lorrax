"""True G-space f-sum-rule Hybertsen-Louie plasmon-pole model (HL-PPM) projected into ISDF.

Implements BerkeleyGW ``frequency_dependence 1`` (Hybertsen & Louie PRB 34, 5390 (1986);
Zhang et al. PRB 40, 3162 (1989); Deslippe et al. CPC 183, 1269 (2012)) in plane-wave
G-space from static ISDF screening ``(V_q, W_0_q)``, valence charge density ``rho(G)``,
and streaming ``zeta_q(G)`` (live ``ZetaG`` without requiring ``write_zeta = true``, or
on-disk ``zeta_q.h5``), then projects the exact G-space HL-GPP correlation interaction
onto ``K`` shared real poles plus an exact static invalid/tail interaction in ISDF space:

    epsinv_{G,G'}(q, 0) - delta_{G,G'} = v(q+G) [Z_q chi^mu(q) Z_q^H]_{G,G'}
    chi^mu(q) = V_q^+ (W_0(q) - V_q) V_q^+ = B_q K_q B_q^H
    Omega^2_{G,G'}(q) = 2 * v(q+G) * [(q+G).(q+G')] * rho_phys(G - G')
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
import inspect
import math
import time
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
    disk_q_spill_policy,
    is_disk_spill,
    is_host_spill,
    put_local_device_shards,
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

#: Exact G-space f-sum-rule core cutoff (Ry) for full-wavefunction-cutoff HL-PPM when
#: the full sphere exceeds ``HL_PPM_HYBRID_MIN_NG``.  All higher-G pairs up to full
#: ``ecutwfc`` are folded into the exact full-cutoff complement
#: ``Delta W_c^tail(q, 0) = V_full chi^mu V_full - V_core chi^mu V_core`` projected onto
#: the shared poles at the free-electron geometric-mean shell pole ``sqrt(E_core * ecut)``.
#: Verified on 600-band 50 Ry 6x6x1 MoS2 SOC: 0.48 meV MAE / 0.50 meV gap parity vs
#: brute-force full-50-Ry HL-GPP while preserving exact full-cutoff static W_0 - V.
HL_PPM_CORE_CUTOFF_RY = 20.0

#: Minimum full-sphere G count before enabling the exact full-cutoff core+tail split.
#: Up to 16,384 G-vectors (covering 50-80 Ry unit cells and medium supercells), the
#: upper-triangle + batched-GEMM exact full-sphere kernel runs in ~2-6 s with 0.000 meV
#: approximation even on deep semicore states; above 16,384 G-vectors (large supercells),
#: the E_core = 20 Ry + exact full-cutoff complement keeps scaling tractable.
HL_PPM_HYBRID_MIN_NG = 16384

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
_TILE_T_BYTES = 128 << 20
_TILE_M_CHUNK_BYTES = 64 << 20

#: Max per-rank GPU HBM allowed for keeping a single q-point's zeta_q(mu, G) device-resident;
#: larger spheres stream tiles from host (_HostZeta1Q) so peak HBM stays strictly O(N_G^0).
_MAX_RESIDENT_ZETA_BYTES = 512 << 20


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
    # Keep upper pole ceiling >= 40 Ry so large-vacuum 2D slabs (where bulk wp ~ 1/sqrt(Lz)
    # shrinks) never clip physical in-layer / atomic plasmon modes (~20-40 Ry).
    w_hi = max(35.0 * wp, 40.0, w_lo * 100.0)
    return np.ascontiguousarray(np.geomspace(w_lo, w_hi, k), dtype=np.float64)


def choose_hl_pole_batch_size(
    n_poles: int,
    mu_pad: int,
    mesh_xy: Mesh,
    *,
    room_bytes: float | None = None,
    stage_plan=None,
    max_pole_batch: int | None = None,
) -> int:
    """Pick pole batch width ``K_blk`` (1..K) bounding per-rank HBM to ``(K_blk + 3) * M``.

    When ``K * M`` fits comfortably in ``0.60 * room``, returns ``K`` (single pass over
    ``zeta``).  On massive systems where ``gn_ppm`` (``~4-5 * M``) fits but ``24 * M``
    would OOM, shrinks ``K_blk`` down to a clean divisor of ``K`` (down to ``K_blk = 1``)
    so peak GPU HBM during HL-PPM stays bounded at ``~4 * M`` — exact parity with ``gn_ppm``.
    """
    k = max(1, int(n_poles))
    ranks = max(1, int(mesh_xy.devices.size))
    face_b = 16.0 * float(int(mu_pad) * int(mu_pad)) / float(ranks)

    eff_room = room_bytes
    if eff_room is None and any(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices):
        from common.stage_plan import resolve_room
        _, r_val = resolve_room("hl_ppm pole batch", mesh_xy=mesh_xy, stage_plan=stage_plan, shared=True)
        eff_room = float(r_val) if r_val > 0 else None

    if eff_room is not None and float(eff_room) > 0.0:
        avail = 0.60 * float(eff_room) - 3.0 * face_b - float(128 << 20)
        max_k = max(1, int(avail // max(face_b, 1.0)))
    else:
        max_k = k

    if max_pole_batch is not None:
        max_k = min(max_k, max(1, int(max_pole_batch)))
    max_k = max(1, min(k, max_k))
    if max_k >= k:
        return k
    # Prefer the largest divisor of K within [max_k // 2, max_k] so every pole
    # batch shares one static shape and one compiled XLA executable.
    for d in range(max_k, max(0, max_k // 2 - 1), -1):
        if d >= 1 and (k % d) == 0:
            return d
    return max_k


def choose_g_tile_size(
    max_ng: int,
    mu_pad: int,
    mesh_xy: Mesh,
    *,
    k_blk: int = 1,
    max_gg_bytes: int = _TILE_GG_BYTES,
    max_z_bytes: int = _TILE_Z_BYTES,
    max_t_bytes: int = _TILE_T_BYTES,
) -> int:
    """Pick one fixed G-tile width ``B_G`` bounding ``(B_G, B_G)``, ``(B_G, mu/p)``, and ``T_I``."""
    p = max(1, int(mesh_xy.shape["x"]))
    ranks = max(1, int(mesh_xy.devices.size))
    ng_m = max(1, int(max_ng))
    bg_gg = max(16, int(math.isqrt(max(1, int(max_gg_bytes) // 16))))
    mu_loc_p = max(1, int(mu_pad) // p)
    bg_z = max(16, int(max_z_bytes) // max(1, 16 * mu_loc_p))
    mu_loc_rank = max(1, int(mu_pad) // ranks)
    bg_t = max(16, int(max_t_bytes) // max(1, 16 * (max(1, int(k_blk)) + 1) * mu_loc_rank))
    bg = min(ng_m, bg_gg, bg_z, bg_t, 512)
    if ng_m <= bg:
        return ng_m
    if bg >= 32:
        return (bg // 32) * 32
    return max(16, (bg // 16) * 16)


def _choose_pole_chunk_size(
    k_blk: int,
    bg: int,
    mu_pad: int,
    mesh_xy: Mesh,
) -> int:
    """Pick a divisor ``c_len`` of ``k_blk`` for batched pole GEMMs & collectives.

    Bounds the ``(c_len, B_G, B_G)`` batched GEMM buffer to ``<= _TILE_M_CHUNK_BYTES``
    (64 MiB) and the ``(c_len, B_G, mu_pad / p)`` gathered contraction buffer to
    ``<= _TILE_T_BYTES`` (128 MiB) while collapsing up to 8 serial poles into one
    cuBLAS ``zgemm`` and one NCCL collective.
    """
    k_b = max(1, int(k_blk))
    p = max(1, int(mesh_xy.shape["x"]))
    mu_loc_p = max(1, int(mu_pad) // p)
    m_bytes_1 = max(1, 16 * int(bg) * int(bg))
    t_bytes_1 = max(1, 16 * int(bg) * mu_loc_p)
    max_c = min(
        k_b,
        8,
        max(1, _TILE_M_CHUNK_BYTES // m_bytes_1),
        max(1, _TILE_T_BYTES // t_bytes_1),
    )
    for c in range(max_c, 0, -1):
        if (k_b % c) == 0:
            return c
    return 1


def _tail_pole_weights_scalar(
    w_tail_ry: float,
    w_nodes_ry: np.ndarray,
) -> tuple[int, float, float, float]:
    """Exact 2-node non-negative rational projection weights for a single tail pole ``w_tail``."""
    w_nodes = np.asarray(w_nodes_ry, dtype=np.float64)
    k_tot = int(len(w_nodes))
    w_eff = float(w_tail_ry)
    w0 = float(w_nodes[0])
    w_last = float(w_nodes[k_tot - 1])
    if w_eff <= w0:
        c0_lo = (2.0 * w_eff * w_eff) / (w_eff * w_eff + w0 * w0)
        return 0, float(c0_lo), 0.0, 0.0
    if w_eff >= w_last:
        cl_hi = (2.0 * w_last * w_last) / (w_eff * w_eff + w_last * w_last)
        return k_tot - 2, 0.0, float(cl_hi), float(1.0 - cl_hi)
    log_w = np.log(w_nodes)
    idx = int(np.clip(np.searchsorted(log_w, math.log(max(w_eff, 1.0e-300)), side="right") - 1, 0, k_tot - 2))
    w_a = float(w_nodes[idx])
    w_b = float(w_nodes[idx + 1])
    w_m2 = w_eff * w_eff
    a_lo = (w_a * w_a) / (w_a * w_a + w_m2)
    a_hi = (w_b * w_b) / (w_b * w_b + w_m2)
    t_mid = float(np.clip((0.5 - a_lo) / max(a_hi - a_lo, 1.0e-30), 0.0, 1.0))
    return idx, 1.0 - t_mid, t_mid, 0.0


def _should_stream_zeta_from_host(
    max_ng_pad: int,
    mu_pad: int,
    mesh_xy: Mesh,
    *,
    room_bytes: float | None = None,
    stage_plan=None,
    force_host_zeta: bool = False,
) -> bool:
    """True when ``zeta_1q`` should stream tiles from host to guarantee ``O(N_G^0)`` GPU HBM."""
    if force_host_zeta:
        return True
    ranks = max(1, int(mesh_xy.devices.size))
    zeta_bytes = 16.0 * float(int(mu_pad)) * float(int(max_ng_pad)) / float(ranks)
    eff_room = room_bytes
    if eff_room is None:
        if not any(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices):
            return False
        from common.stage_plan import resolve_room
        r_val, _ = resolve_room("hl_ppm zeta staging", mesh_xy=mesh_xy, stage_plan=stage_plan, shared=True)
        eff_room = float(r_val) if r_val > 0 else None
    if eff_room is not None and float(eff_room) > 0.0:
        cap = min(float(_MAX_RESIDENT_ZETA_BYTES), 0.20 * float(eff_room))
    else:
        cap = float(_MAX_RESIDENT_ZETA_BYTES)
    return zeta_bytes > cap


class _HostZeta1Q:
    """Host-resident per-device ``(ng_pad, mu_pad // P)`` C-contiguous shards for ``O(N_G^0)`` HBM."""

    def __init__(self, shards: dict, *, mu_pad: int, ng_pad: int, mesh_xy: Mesh):
        self.shards = shards
        self.mu_pad = int(mu_pad)
        self.ng_pad = int(ng_pad)
        self.mesh_xy = mesh_xy
        self._sh_xy = NamedSharding(mesh_xy, P(None, ("x", "y")))

    def tile_xy(self, g0: int, bg: int) -> jax.Array:
        """Stage one ``(B_G, mu_pad)`` tile onto ``P(None, ('x', 'y'))`` with zero collectives."""
        g0_i = int(g0)
        g1_i = g0_i + int(bg)
        devs = self._sh_xy.addressable_devices
        return put_local_device_shards(
            (int(bg), self.mu_pad),
            self._sh_xy,
            [(d, self.shards[d][g0_i:g1_i]) for d in devs],
        )

    def close(self) -> None:
        self.shards.clear()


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
    room_bytes: int | None = None,
    stage_plan=None,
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

    from common.stage_plan import resolve_room
    agreed_room = resolve_room("hl_ppm rho", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes, shared=True)[0] or None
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
    if rho_r_arr is not rho_r_f64 and isinstance(rho_r_arr, jax.Array) and not rho_r_arr.is_deleted():
        rho_r_arr.delete()
    rho_g_raw = rho_r_to_G(rho_r_f64, mesh=mesh_xy)
    if isinstance(rho_r_f64, jax.Array) and not rho_r_f64.is_deleted():
        rho_r_f64.delete()
    rho_g_out = jax.lax.with_sharding_constraint(
        rho_g_raw * (cell_volume / float(nr)), rep
    )
    if rho_g_out is not rho_g_raw and isinstance(rho_g_raw, jax.Array) and not rho_g_raw.is_deleted():
        rho_g_raw.delete()
    return rho_g_out


# ---------------------------------------------------------------------------
# Distributed 2D square-mesh hoisted G-space HL-PPM -> ISDF kernels
# ---------------------------------------------------------------------------


def _hl_tile_weights_core(
    I_eps, Omega2, live_mask, w_nodes, log_w_nodes, fallback_omega,
    *, inv_code: int, k_total: int,
):
    """Exact Zhang/BGW HL-GPP pole classification and non-negative shared-pole weights."""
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

    if inv_code == 2:
        dyn_mask = valid | invalid
        w_eff = jnp.where(invalid, fallback_omega, wtilde)
        c_st_inv = jnp.zeros_like(w_eff)
    elif inv_code == 0:
        dyn_mask = valid
        w_eff = wtilde
        c_st_inv = jnp.zeros_like(w_eff)
    else:
        dyn_mask = valid
        w_eff = wtilde
        c_st_inv = jnp.where(invalid, 1.0, 0.0)

    w0 = w_nodes[0]
    w_last = w_nodes[k_total - 1]
    m_lo = dyn_mask & (w_eff <= w0)
    m_hi = dyn_mask & (w_eff >= w_last)
    m_mid = dyn_mask & (w_eff > w0) & (w_eff < w_last)

    w_safe = jnp.where(m_mid, w_eff, w0)
    lw = jnp.log(jnp.maximum(w_safe, 1.0e-300))
    idx_raw = jnp.searchsorted(log_w_nodes, lw, side="right") - 1
    idx_mid = jnp.clip(idx_raw, 0, k_total - 2).astype(jnp.int32)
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
        jnp.where(m_hi, jnp.int32(k_total - 2), jnp.int32(0)),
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


def _hl_accum_j_tile_core(
    A_I_xy, Z_J_xy,
    gv_I, gv_J,
    qG_I, qG_J,
    v_I, v_J,
    live_I, live_J,
    rho_G_box,
    w_nodes, log_w_nodes,
    cell_volume, fallback_omega,
    is_diag, p_start,
    T_p_xy, T_st_xy, pw_i, stats_acc,
    *, k_total: int, k_blk: int, pole_chunk: int, inv_code: int,
    compute_static: bool, compute_stats: bool,
):
    """Full-2D ``1/P`` upper-triangle accumulation of ``T_I^{(p)} += M_{IJ}^{(p)} Z_J``.

    Exploits exact Hermiticity ``M_{JI}^{(p)} = (M_{IJ}^{(p)})^H`` (since ``v_I`` cancels
    identically out of ``lambda_{IJ} = Omega2_{IJ} / I_eps_{IJ}``): callers sweep only
    ``J >= I``, weighting diagonal tiles by ``1`` and off-diagonal tiles by ``2`` so the
    final ``0.5 * (R + R^H)`` reproduces the exact full ``(I, J)`` sum at half the work.
    Poles are contracted in contiguous chunks of ``pole_chunk`` via a single batched
    cuBLAS ``zgemm`` with zero ``lax.cond`` GPU stalls.
    """
    bg = int(A_I_xy.shape[0])
    mu_r = int(Z_J_xy.shape[1])
    S_IJ = ordered_psum(A_I_xy @ jnp.conj(Z_J_xy).T, ("x", "y"))
    S_IJ = jnp.where(is_diag, 0.5 * (S_IJ + jnp.conj(S_IJ.T)), S_IJ)
    live_IJ = live_I[:, None] & live_J[None, :]
    v_prod = v_I[:, None] * v_J[None, :]
    v_geo = jnp.sqrt(jnp.maximum(v_prod, 0.0))
    # Symmetric-coulomb dielectric & f-sum forms: I_eps_sym_{JI} = conj(I_eps_sym_{IJ})
    # and Omega2_sym_{JI} = conj(Omega2_sym_{IJ}), with exact identical ratio
    # lambda = Omega2_sym / I_eps_sym = -2 * [(q+G).(q+G')] * rho(G-G') / S_{G,G'}.
    I_eps_sym = jnp.where(live_IJ, -v_geo * S_IJ, 0.0 + 0.0j)
    Wc0_IJ = jnp.where(live_IJ, v_prod * S_IJ, 0.0 + 0.0j)

    nx, ny, nz = rho_G_box.shape
    dG = gv_I[:, None, :] - gv_J[None, :, :]
    rho_diff = rho_G_box[
        jnp.mod(dG[..., 0], nx),
        jnp.mod(dG[..., 1], ny),
        jnp.mod(dG[..., 2], nz),
    ]
    del cell_volume
    dot_qG = qG_I @ qG_J.T
    Omega2_sym = jnp.where(
        live_IJ,
        (2.0 * v_geo) * dot_qG * rho_diff,
        0.0 + 0.0j,
    )
    idx_lo, wt_lo, wt_hi, c_st, cnt = _hl_tile_weights_core(
        I_eps_sym, Omega2_sym, live_IJ, w_nodes, log_w_nodes, fallback_omega,
        inv_code=inv_code, k_total=k_total,
    )

    tri_wt = jnp.where(is_diag, jnp.float64(1.0), jnp.float64(2.0))
    stat_wt = jnp.where(is_diag, jnp.int64(1), jnp.int64(2))
    stats_new = (stats_acc + stat_wt * cnt) if compute_stats else stats_acc
    Wc0_tri = Wc0_IJ * tri_wt
    if compute_static:
        T_st_new = T_st_xy + ((Wc0_tri * c_st) @ Z_J_xy)
    else:
        T_st_new = T_st_xy

    c_len = int(pole_chunk)
    n_chunks = int(k_blk) // c_len
    c_offsets = jnp.arange(c_len, dtype=jnp.int32)

    def _chunk_body(c_idx, carry):
        T_c, pw_c = carry
        c0 = c_idx * c_len
        p_ids = p_start + c0 + c_offsets
        c_mat = (
            jnp.where(idx_lo[None, :, :] == p_ids[:, None, None], wt_lo[None, :, :], 0.0)
            + jnp.where((idx_lo[None, :, :] + 1) == p_ids[:, None, None], wt_hi[None, :, :], 0.0)
        )
        w_c = jax.lax.dynamic_slice_in_dim(w_nodes, p_start + c0, c_len, axis=0)
        M_c = (-0.5 * w_c[:, None, None]) * (Wc0_tri[None, :, :] * c_mat)
        dT_c = (M_c.reshape(c_len * bg, bg) @ Z_J_xy).reshape(c_len, bg, mu_r)
        dpw = jnp.sum(jnp.abs(M_c), axis=(1, 2), dtype=jnp.float64)
        if n_chunks == 1:
            return T_c + dT_c, pw_c + dpw
        T_prev = jax.lax.dynamic_slice_in_dim(T_c, c0, c_len, axis=0)
        T_c = jax.lax.dynamic_update_slice_in_dim(T_c, T_prev + dT_c, c0, axis=0)
        pw_prev = jax.lax.dynamic_slice_in_dim(pw_c, c0, c_len, axis=0)
        pw_c = jax.lax.dynamic_update_slice_in_dim(pw_c, pw_prev + dpw, c0, axis=0)
        return T_c, pw_c

    if n_chunks == 1:
        T_p_new, pw_new = _chunk_body(jnp.int32(0), (T_p_xy, pw_i))
    else:
        T_p_new, pw_new = jax.lax.fori_loop(0, n_chunks, _chunk_body, (T_p_xy, pw_i))
    return T_p_new, T_st_new, pw_new, stats_new


def _hl_contract_i_tile_core(
    Z_I_x, T_p_xy, T_st_xy, pw_i, R_acc, Wst_acc,
    *, p: int, k_blk: int, pole_chunk: int, compute_static: bool,
):
    """Hoisted outer contraction ``R_p += Z_I^H @ T_I^{(p)}`` once per row tile ``I``.

    Batches ``pole_chunk`` poles per ``all_gather`` + ``to_transpose_partner`` + cuBLAS
    ``zgemm`` (reducing NCCL launches and GEMM dispatches by up to 8x vs per-pole loops).
    """
    del pw_i
    bg = int(Z_I_x.shape[0])
    mu_x = int(Z_I_x.shape[1])
    Z_I_x_H = jnp.conj(Z_I_x).T  # (mu_pad // p, B_G) on P('x', None)

    if compute_static:
        T_st_x = jnp.swapaxes(
            jax.lax.all_gather(jnp.swapaxes(T_st_xy, 0, 1), "y", axis=0, tiled=True),
            0, 1,
        )
        T_st_y = to_transpose_partner(T_st_x, p)
        Wst_new = Wst_acc + (Z_I_x_H @ T_st_y)
    else:
        Wst_new = Wst_acc

    c_len = int(pole_chunk)
    n_chunks = int(k_blk) // c_len

    def _contract_chunk(c_idx, R_c):
        c0 = c_idx * c_len
        T_ch = T_p_xy if n_chunks == 1 else jax.lax.dynamic_slice_in_dim(T_p_xy, c0, c_len, axis=0)
        # Always gather along axis=0 (XLA 0.12 CPU aborts on non-leading tiled all_gather).
        T_x = jnp.moveaxis(
            jax.lax.all_gather(jnp.moveaxis(T_ch, 2, 0), "y", axis=0, tiled=True),
            0, 2,
        )
        T_y = to_transpose_partner(T_x, p)
        mu_y = int(T_y.shape[2])
        T_y_2d = jnp.transpose(T_y, (1, 0, 2)).reshape(bg, c_len * mu_y)
        dR = jnp.transpose((Z_I_x_H @ T_y_2d).reshape(mu_x, c_len, mu_y), (1, 0, 2))
        if n_chunks == 1:
            return R_c + dR
        R_prev = jax.lax.dynamic_slice_in_dim(R_c, c0, c_len, axis=0)
        return jax.lax.dynamic_update_slice_in_dim(R_c, R_prev + dR, c0, axis=0)

    if n_chunks == 1:
        R_new = _contract_chunk(jnp.int32(0), R_acc)
    else:
        R_new = jax.lax.fori_loop(0, n_chunks, _contract_chunk, R_acc)
    return R_new, Wst_new


@lru_cache(maxsize=32)
def _get_process_i_tile_program(
    mesh: Mesh,
    B_G: int,
    K_total: int,
    K_blk: int,
    pole_chunk: int,
    inv_code: int,
    compute_static: bool,
    compute_stats: bool,
):
    """Fused GPU-resident row-tile kernel: prepares ``A_I``, sweeps ``J >= I``, contracts ``R_acc``.

    Uses runtime ``n_tiles_q`` and ``p_start`` over a constant run-wide padded ``zeta_work``
    so ONE compiled XLA executable serves every q-point and every pole batch.
    """
    bg = int(B_G)
    k_tot = int(K_total)
    k_b = int(K_blk)
    c_len = int(pole_chunk)
    code_int = int(inv_code)
    do_st = bool(compute_static)
    do_stat = bool(compute_stats)
    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"HL-PPM requires a square mesh, got {dict(mesh.shape)}")

    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))

    def _local(
        zeta_loc, chi_loc,
        gvecs_all, qG_all, v_all, live_all,
        rho_G_box, w_nodes, log_w_nodes,
        cell_volume, fallback_omega,
        i_tile, n_tiles_q, p_start,
        R_acc, Wst_acc, pole_wt_acc, stats_acc,
    ):
        gi0 = i_tile * bg
        z_i_sl = jax.lax.dynamic_slice_in_dim(zeta_loc, gi0, bg, axis=2)[0]  # (mu_r, bg)
        mu_r = z_i_sl.shape[0]
        Z_I_x = jnp.swapaxes(jax.lax.all_gather(z_i_sl, "y", axis=0, tiled=True), 0, 1)
        A_I_y = ordered_psum(Z_I_x @ chi_loc[0], "x")
        A_I_x = to_transpose_partner(A_I_y, p)
        ry = jax.lax.axis_index("y")
        A_I_xy = jax.lax.dynamic_slice_in_dim(A_I_x, ry * mu_r, mu_r, axis=1)

        gv_I = jax.lax.dynamic_slice_in_dim(gvecs_all, gi0, bg, axis=0)
        qG_I = jax.lax.dynamic_slice_in_dim(qG_all, gi0, bg, axis=0)
        v_I = jax.lax.dynamic_slice_in_dim(v_all, gi0, bg, axis=0)
        live_I = jax.lax.dynamic_slice_in_dim(live_all, gi0, bg, axis=0)

        T_p_init = jnp.zeros((k_b, bg, mu_r), dtype=jnp.complex128)
        T_st_init = (
            jnp.zeros((bg, mu_r), dtype=jnp.complex128) if do_st
            else jnp.zeros((1, 1), dtype=jnp.complex128)
        )
        pw_i_init = jnp.zeros((k_b,), dtype=jnp.float64)

        def _j_body(j_tile, carry):
            T_p_c, T_st_c, pw_c, st_c = carry
            gj0 = j_tile * bg
            Z_J_xy = jnp.swapaxes(
                jax.lax.dynamic_slice_in_dim(zeta_loc, gj0, bg, axis=2)[0], 0, 1,
            )
            gv_J = jax.lax.dynamic_slice_in_dim(gvecs_all, gj0, bg, axis=0)
            qG_J = jax.lax.dynamic_slice_in_dim(qG_all, gj0, bg, axis=0)
            v_J = jax.lax.dynamic_slice_in_dim(v_all, gj0, bg, axis=0)
            live_J = jax.lax.dynamic_slice_in_dim(live_all, gj0, bg, axis=0)
            return _hl_accum_j_tile_core(
                A_I_xy, Z_J_xy,
                gv_I, gv_J, qG_I, qG_J, v_I, v_J, live_I, live_J,
                rho_G_box, w_nodes, log_w_nodes,
                cell_volume, fallback_omega,
                j_tile == i_tile, p_start,
                T_p_c, T_st_c, pw_c, st_c,
                k_total=k_tot, k_blk=k_b, pole_chunk=c_len, inv_code=code_int,
                compute_static=do_st, compute_stats=do_stat,
            )

        T_p_xy, T_st_xy, pw_i, stats_new = jax.lax.fori_loop(
            i_tile, n_tiles_q, _j_body, (T_p_init, T_st_init, pw_i_init, stats_acc),
        )
        R_new, Wst_new = _hl_contract_i_tile_core(
            Z_I_x, T_p_xy, T_st_xy, pw_i, R_acc, Wst_acc,
            p=p, k_blk=k_b, pole_chunk=c_len, compute_static=do_st,
        )
        return R_new, Wst_new, pole_wt_acc + pw_i, stats_new

    in_specs = (
        P(None, ("x", "y"), None), P(None, "x", "y"),
        P(), P(), P(), P(),
        P(), P(), P(),
        P(), P(),
        P(), P(), P(),
        P(None, "x", "y"), P("x", "y"), P(), P(),
    )
    out_specs = (P(None, "x", "y"), P("x", "y"), P(), P())
    smap = shard_map(
        _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False,
    )
    in_shardings = (
        mush, face,
        rep, rep, rep, rep,
        rep, rep, rep,
        rep, rep,
        rep, rep, rep,
        sh_r, sh_w, rep, rep,
    )
    out_shardings = (sh_r, sh_w, rep, rep)
    return jax.jit(
        smap,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        donate_argnums=(14, 15, 16, 17),
    )


@lru_cache(maxsize=16)
def _get_prepare_row_tile_host_program(mesh: Mesh):
    """Host-streamed mode: ``(Z_I_xy, chi_mu) -> (Z_I_x, A_I_xy)`` at ``O(N_G^0)`` GPU HBM."""
    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"HL-PPM requires a square mesh, got {dict(mesh.shape)}")
    sh_xy = NamedSharding(mesh, P(None, ("x", "y")))
    sh_x = NamedSharding(mesh, P(None, "x"))
    face = NamedSharding(mesh, P(None, "x", "y"))

    def _local(Z_I_xy, chi_loc):
        mu_r = Z_I_xy.shape[1]
        Z_I_x = jnp.swapaxes(
            jax.lax.all_gather(jnp.swapaxes(Z_I_xy, 0, 1), "y", axis=0, tiled=True),
            0, 1,
        )
        A_I_y = ordered_psum(Z_I_x @ chi_loc[0], "x")
        A_I_x = to_transpose_partner(A_I_y, p)
        ry = jax.lax.axis_index("y")
        A_I_xy = jax.lax.dynamic_slice_in_dim(A_I_x, ry * mu_r, mu_r, axis=1)
        return Z_I_x, A_I_xy

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, ("x", "y")), P(None, "x", "y")),
        out_specs=(P(None, "x"), P(None, ("x", "y"))),
        check_vma=False,
    )
    return jax.jit(smap, in_shardings=(sh_xy, face), out_shardings=(sh_x, sh_xy))


@lru_cache(maxsize=32)
def _get_accum_t_tile_host_program(
    mesh: Mesh,
    B_G: int,
    K_total: int,
    K_blk: int,
    pole_chunk: int,
    inv_code: int,
    compute_static: bool,
    compute_stats: bool,
):
    """Host-streamed mode: accumulate one ``J >= I`` tile into ``(T_p_xy, T_st_xy, pw_i, stats)``."""
    bg = int(B_G)
    k_tot = int(K_total)
    k_b = int(K_blk)
    c_len = int(pole_chunk)
    code_int = int(inv_code)
    do_st = bool(compute_static)
    do_stat = bool(compute_stats)

    sh_xy = NamedSharding(mesh, P(None, ("x", "y")))
    sh_tp = NamedSharding(mesh, P(None, None, ("x", "y")))
    rep = NamedSharding(mesh, P())
    st_spec = P(None, ("x", "y")) if do_st else P()
    sh_st = sh_xy if do_st else rep

    def _local(
        A_I_xy, Z_J_xy,
        gvecs_all, qG_all, v_all, live_all, gi0, gj0,
        rho_G_box, w_nodes, log_w_nodes,
        cell_volume, fallback_omega, is_diag, p_start,
        T_p_xy, T_st_xy, pw_i, stats_acc,
    ):
        gv_I = jax.lax.dynamic_slice_in_dim(gvecs_all, gi0, bg, axis=0)
        gv_J = jax.lax.dynamic_slice_in_dim(gvecs_all, gj0, bg, axis=0)
        qG_I = jax.lax.dynamic_slice_in_dim(qG_all, gi0, bg, axis=0)
        qG_J = jax.lax.dynamic_slice_in_dim(qG_all, gj0, bg, axis=0)
        v_I = jax.lax.dynamic_slice_in_dim(v_all, gi0, bg, axis=0)
        v_J = jax.lax.dynamic_slice_in_dim(v_all, gj0, bg, axis=0)
        live_I = jax.lax.dynamic_slice_in_dim(live_all, gi0, bg, axis=0)
        live_J = jax.lax.dynamic_slice_in_dim(live_all, gj0, bg, axis=0)
        return _hl_accum_j_tile_core(
            A_I_xy, Z_J_xy,
            gv_I, gv_J, qG_I, qG_J, v_I, v_J, live_I, live_J,
            rho_G_box, w_nodes, log_w_nodes,
            cell_volume, fallback_omega, is_diag, p_start,
            T_p_xy, T_st_xy, pw_i, stats_acc,
            k_total=k_tot, k_blk=k_b, pole_chunk=c_len, inv_code=code_int,
            compute_static=do_st, compute_stats=do_stat,
        )

    in_specs = (
        P(None, ("x", "y")), P(None, ("x", "y")),
        P(), P(), P(), P(), P(), P(),
        P(), P(), P(),
        P(), P(), P(), P(),
        P(None, None, ("x", "y")), st_spec, P(), P(),
    )
    out_specs = (P(None, None, ("x", "y")), st_spec, P(), P())
    smap = shard_map(
        _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False,
    )
    in_shardings = (
        sh_xy, sh_xy,
        rep, rep, rep, rep, rep, rep,
        rep, rep, rep,
        rep, rep, rep, rep,
        sh_tp, sh_st, rep, rep,
    )
    out_shardings = (sh_tp, sh_st, rep, rep)
    return jax.jit(
        smap,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        donate_argnums=(15, 16, 17, 18),
    )


@lru_cache(maxsize=32)
def _get_contract_i_tile_host_program(
    mesh: Mesh, K_blk: int, pole_chunk: int, compute_static: bool,
):
    """Host-streamed mode: hoisted ``R_acc += Z_I^H @ T_I`` contraction once per row tile ``I``."""
    p = int(mesh.shape["x"])
    k_b = int(K_blk)
    c_len = int(pole_chunk)
    do_st = bool(compute_static)
    sh_x = NamedSharding(mesh, P(None, "x"))
    sh_xy = NamedSharding(mesh, P(None, ("x", "y")))
    sh_tp = NamedSharding(mesh, P(None, None, ("x", "y")))
    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())
    st_spec = P(None, ("x", "y")) if do_st else P()
    sh_st = sh_xy if do_st else rep

    def _local(Z_I_x, T_p_xy, T_st_xy, pw_i, R_acc, Wst_acc, pole_wt_acc):
        R_new, Wst_new = _hl_contract_i_tile_core(
            Z_I_x, T_p_xy, T_st_xy, pw_i, R_acc, Wst_acc,
            p=p, k_blk=k_b, pole_chunk=c_len, compute_static=do_st,
        )
        return R_new, Wst_new, pole_wt_acc + pw_i

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(
            P(None, "x"), P(None, None, ("x", "y")), st_spec, P(),
            P(None, "x", "y"), P("x", "y"), P(),
        ),
        out_specs=(P(None, "x", "y"), P("x", "y"), P()),
        check_vma=False,
    )
    return jax.jit(
        smap,
        in_shardings=(sh_x, sh_tp, sh_st, rep, sh_r, sh_w, rep),
        out_shardings=(sh_r, sh_w, rep),
        donate_argnums=(4, 5, 6),
    )


@lru_cache(maxsize=16)
def _get_v_core_1q_program(mesh: Mesh, B_G: int):
    """Build core bare Coulomb ``V_core = Z_core^H diag(v_core) Z_core`` on ``P(None,'x','y')``."""
    bg = int(B_G)
    p = int(mesh.shape["x"])
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())
    face = NamedSharding(mesh, P(None, "x", "y"))

    def _local(zeta_loc, v_all, n_tiles_q, mask_1d):
        mu_r = zeta_loc.shape[1]
        mu_x = mu_r * p
        rx = jax.lax.axis_index("x")
        ry = jax.lax.axis_index("y")
        V_init = jnp.zeros((mu_x, mu_x), dtype=jnp.complex128)

        def _body(i_tile, V_acc):
            gi0 = i_tile * bg
            z_i_sl = jax.lax.dynamic_slice_in_dim(zeta_loc, gi0, bg, axis=2)[0]
            Z_I_x = jnp.swapaxes(jax.lax.all_gather(z_i_sl, "y", axis=0, tiled=True), 0, 1)
            Z_I_y = to_transpose_partner(Z_I_x, p)
            v_i = jax.lax.dynamic_slice_in_dim(v_all, gi0, bg, axis=0)
            return V_acc + (jnp.conj(Z_I_x).T @ (v_i[:, None] * Z_I_y))

        V_raw = jax.lax.fori_loop(0, n_tiles_q, _body, V_init)
        V_h = 0.5 * (V_raw + jnp.conj(to_transpose_partner(V_raw, p)).T)
        mx = jax.lax.dynamic_slice_in_dim(mask_1d, rx * mu_x, mu_x, axis=0)
        my = jax.lax.dynamic_slice_in_dim(mask_1d, ry * mu_x, mu_x, axis=0)
        V_h = jnp.where(mx[:, None] & my[None, :], V_h, jnp.zeros((), dtype=V_h.dtype))
        return V_h[None, :, :]

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, ("x", "y"), None), P(), P(), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(smap, in_shardings=(mush, rep, rep, rep), out_shardings=face)


@lru_cache(maxsize=16)
def _get_v_core_tile_host_program(mesh: Mesh, B_G: int):
    """Host-streamed mode: accumulate one ``B_G`` tile into ``V_core`` on ``P(None,'x','y')``."""
    bg = int(B_G)
    p = int(mesh.shape["x"])
    sh_xy = NamedSharding(mesh, P(None, ("x", "y")))
    rep = NamedSharding(mesh, P())
    face = NamedSharding(mesh, P(None, "x", "y"))

    def _local(Z_I_xy, v_all, gi0, V_acc):
        v_i = jax.lax.dynamic_slice_in_dim(v_all, gi0, bg, axis=0)
        Z_I_x = jnp.swapaxes(
            jax.lax.all_gather(jnp.swapaxes(Z_I_xy, 0, 1), "y", axis=0, tiled=True),
            0, 1,
        )
        Z_I_y = to_transpose_partner(Z_I_x, p)
        return V_acc + (jnp.conj(Z_I_x).T @ (v_i[:, None] * Z_I_y))[None, :, :]

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, ("x", "y")), P(), P(), P(None, "x", "y")),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(sh_xy, rep, rep, face), out_shardings=face, donate_argnums=(3,),
    )


@lru_cache(maxsize=16)
def _get_herm_mask_face_program(mesh: Mesh, scale: float = 0.5):
    """Symmetrize ``scale * (A + A^H)`` and apply ``mu_active_mask`` on ``P(None,'x','y')``."""
    p = int(mesh.shape["x"])
    sc = float(scale)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())

    def _local(A_loc, mask_1d):
        rx = jax.lax.axis_index("x")
        ry = jax.lax.axis_index("y")
        mp = A_loc.shape[1]
        a0 = A_loc[0]
        a_h = sc * (a0 + jnp.conj(to_transpose_partner(a0, p)).T)
        mx = jax.lax.dynamic_slice_in_dim(mask_1d, rx * mp, mp, axis=0)
        my = jax.lax.dynamic_slice_in_dim(mask_1d, ry * mp, mp, axis=0)
        a_h = jnp.where(mx[:, None] & my[None, :], a_h, jnp.zeros((), dtype=a_h.dtype))
        return a_h[None, :, :]

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(face, rep), out_shardings=face, donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _get_add_scaled_pole_program(mesh: Mesh):
    """Donated in-place ``R_blk[p_loc] += coeff * Delta_2d`` on ``P(None,'x','y')``."""
    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())

    def _local(R_loc, delta_loc, p_loc, coeff):
        return R_loc.at[p_loc].add(coeff * delta_loc)

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, "x", "y"), P("x", "y"), P(), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(sh_r, sh_w, rep, rep), out_shardings=sh_r, donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _get_add_scaled_wst_program(mesh: Mesh):
    """Donated in-place ``Wst += coeff * Delta_2d`` on ``P('x','y')``."""
    sh_w = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())

    def _local(W_loc, delta_loc, coeff):
        return W_loc + coeff * delta_loc

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P("x", "y"), P("x", "y"), P()),
        out_specs=P("x", "y"),
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(sh_w, sh_w, rep), out_shardings=sh_w, donate_argnums=(0,),
    )


def _compute_tail_complement_1q(
    *,
    V_full_1q: jax.Array,
    V_core_1q: jax.Array,
    chi_mu_1q: jax.Array,
    mask_dev: jax.Array,
    mesh_xy: Mesh,
    consume_v_full: bool = False,
) -> tuple[jax.Array, float]:
    """Compute exact full-cutoff tail complement on ``P('x','y')``:

        Delta W_c^tail(q, 0) = V_full chi^mu V_full - V_core chi^mu V_core
                             = (V_tail chi^mu V_mid) + (V_tail chi^mu V_mid)^H
    where ``V_tail = V_full - V_core`` and ``V_mid = 0.5 * (V_full + V_core)``.
    """
    from gw.epsmat_export import _pm

    V_tail = V_full_1q - V_core_1q
    V_mid = 0.5 * (V_full_1q + V_core_1q)
    if consume_v_full and isinstance(V_full_1q, jax.Array) and not V_full_1q.is_deleted():
        V_full_1q.delete()
    if isinstance(V_core_1q, jax.Array) and not V_core_1q.is_deleted():
        V_core_1q.delete()
    del V_core_1q

    M_tmp = _pm(V_tail, chi_mu_1q, mesh_xy)
    if isinstance(V_tail, jax.Array) and not V_tail.is_deleted():
        V_tail.delete()
    del V_tail

    D_raw = _pm(M_tmp, V_mid, mesh_xy)
    for _t in (M_tmp, V_mid):
        if isinstance(_t, jax.Array) and not _t.is_deleted():
            _t.delete()
    del M_tmp, V_mid

    D_sym_1q = _get_herm_mask_face_program(mesh_xy, scale=1.0)(D_raw, mask_dev)
    delta_2d = D_sym_1q[0]
    if delta_2d is not D_sym_1q and isinstance(D_sym_1q, jax.Array) and not D_sym_1q.is_deleted():
        D_sym_1q.delete()
    norm_tail = float(jax.device_get(jnp.sum(jnp.abs(delta_2d), dtype=jnp.float64)))
    return delta_2d, norm_tail


@lru_cache(maxsize=32)
def _get_zero_t_tile_program(mesh: Mesh, K_blk: int, B_G: int, mu_pad: int, compute_static: bool):
    """Allocate zeroed ``(T_p_xy, T_st_xy, pw_i)`` on ``P(None, None, ('x','y'))``."""
    k_b, bg, mp = int(K_blk), int(B_G), int(mu_pad)
    do_st = bool(compute_static)
    sh_tp = NamedSharding(mesh, P(None, None, ("x", "y")))
    sh_xy = NamedSharding(mesh, P(None, ("x", "y")))
    rep = NamedSharding(mesh, P())
    sh_st = sh_xy if do_st else rep

    @partial(jax.jit, out_shardings=(sh_tp, sh_st, rep))
    def _zeros():
        t_p = jnp.zeros((k_b, bg, mp), dtype=jnp.complex128)
        t_st = jnp.zeros((bg, mp), dtype=jnp.complex128) if do_st else jnp.zeros((1, 1), dtype=jnp.complex128)
        pw = jnp.zeros((k_b,), dtype=jnp.float64)
        return t_p, t_st, pw

    return _zeros


@lru_cache(maxsize=16)
def _get_finalize_1q_program(mesh: Mesh, compute_static: bool = True):
    """Cached donated in-place Hermitianization + inactive-mu masking with ``O(1 * M)`` scratch."""
    p = int(mesh.shape["x"])
    do_st = bool(compute_static)
    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())

    def _local(R_loc, Wst_loc, mask_1d):
        rx = jax.lax.axis_index("x")
        ry = jax.lax.axis_index("y")
        mp = R_loc.shape[1]
        mx = jax.lax.dynamic_slice_in_dim(mask_1d, rx * mp, mp, axis=0)
        my = jax.lax.dynamic_slice_in_dim(mask_1d, ry * mp, mp, axis=0)
        m2 = mx[:, None] & my[None, :]
        zero = jnp.zeros((), dtype=R_loc.dtype)

        def _body(i, R_c):
            r_i = R_c[i]
            r_h = 0.5 * (r_i + jnp.conj(to_transpose_partner(r_i, p)).T)
            r_h = jnp.where(m2, r_h, zero)
            return R_c.at[i].set(r_h)

        R_out = jax.lax.fori_loop(0, R_loc.shape[0], _body, R_loc)
        if do_st:
            w_h = 0.5 * (Wst_loc + jnp.conj(to_transpose_partner(Wst_loc, p)).T)
            w_h = jnp.where(m2, w_h, zero)
        else:
            w_h = Wst_loc
        return R_out, w_h

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, "x", "y"), P("x", "y"), P()),
        out_specs=(P(None, "x", "y"), P("x", "y")),
        check_vma=False,
    )
    return jax.jit(
        smap,
        in_shardings=(sh_r, sh_w, rep),
        out_shardings=(sh_r, sh_w),
        donate_argnums=(0, 1),
    )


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


@lru_cache(maxsize=16)
def _get_pad_filter_theta_zeta_program(mesh: Mesh, n_pad: int):
    """Fused gather + Theta-even projection + zero-pad to ``n_pad`` in ONE pass."""
    del n_pad
    mush = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    def _local(z_loc, slots, partner_slots, active_mask_g):
        z_p = jnp.pad(z_loc, ((0, 0), (0, 0), (0, 1)))
        g_cur = jnp.take(z_p, slots, axis=2)
        g_par = jnp.conj(jnp.take(z_p, partner_slots, axis=2))
        even = 0.5 * (g_cur + g_par)
        return jnp.where(active_mask_g[None, None, :], even, jnp.zeros((), dtype=even.dtype))

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, ("x", "y"), None), P(), P(), P()),
        out_specs=P(None, ("x", "y"), None),
        check_vma=False,
    )
    return jax.jit(smap, in_shardings=(mush, rep, rep, rep), out_shardings=mush)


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


@lru_cache(maxsize=32)
def _get_zero_1q_acc_program(mesh: Mesh, K_blk: int, mu_pad: int, compute_static: bool = True):
    """Allocate zeroed 1-q ``(R_acc, Wst_acc)`` on 2D square-mesh faces."""
    k_int, mp = int(K_blk), int(mu_pad)
    p = int(mesh.shape["x"])
    do_st = bool(compute_static)
    sh_r = NamedSharding(mesh, P(None, "x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y"))

    @partial(jax.jit, out_shardings=(sh_r, sh_w))
    def _zeros():
        return (
            jnp.zeros((k_int, mp, mp), dtype=jnp.complex128),
            jnp.zeros((mp, mp) if do_st else (p, p), dtype=jnp.complex128),
        )

    return _zeros


@lru_cache(maxsize=16)
def _get_zero_v_core_1q_program(mesh: Mesh, mu_pad: int):
    """Allocate zeroed 1-q ``V_core`` ``(1, mu_pad, mu_pad)`` directly sharded on ``P(None,'x','y')``."""
    mp = int(mu_pad)
    face = NamedSharding(mesh, P(None, "x", "y"))

    @partial(jax.jit, out_shardings=face)
    def _zeros():
        return jnp.zeros((1, mp, mp), dtype=jnp.complex128)

    return _zeros


@lru_cache(maxsize=16)
def _get_zero_hl_resident_outputs_program(mesh: Mesh, K: int, n_q: int, mu_pad: int):
    """Allocate zeroed resident ``(R_res_4d, Wst_res_3d)`` directly sharded on 2D faces."""
    k_int, nq_int, mp = int(K), int(n_q), int(mu_pad)
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    @partial(jax.jit, out_shardings=(sh_4d, face_sh))
    def _zeros():
        return (
            jnp.zeros((k_int, nq_int, mp, mp), dtype=jnp.complex128),
            jnp.zeros((nq_int, mp, mp), dtype=jnp.complex128),
        )

    return _zeros


@lru_cache(maxsize=8)
def _get_update_4d_q_slice_program(mesh: Mesh):
    """Donated in-place write of ``R_1q`` ``(K, mu, mu)`` into ``(K, n_q, mu, mu)`` at axis 1."""
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())

    def _local(dst, src, iq):
        return jax.lax.dynamic_update_slice_in_dim(dst, src[:, None, :, :], iq, axis=1)

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(None, "x", "y"), P()),
        out_specs=P(None, None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(sh_4d, sh_3d, rep), out_shardings=sh_4d, donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _get_update_3d_q_slice_program(mesh: Mesh):
    """Donated in-place write of ``Wst_1q`` ``(mu, mu)`` into ``(n_q, mu, mu)`` at axis 0."""
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    sh_2d = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())

    def _local(dst, src, iq):
        return jax.lax.dynamic_update_slice_in_dim(dst, src[None, :, :], iq, axis=0)

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, "x", "y"), P("x", "y"), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(sh_3d, sh_2d, rep), out_shardings=sh_3d, donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _get_update_pole_batch_program(mesh: Mesh):
    """Donated in-place write of ``R_blk`` ``(K_blk, mu, mu)`` into ``R_full`` ``(K, mu, mu)``."""
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())

    def _local(dst, src, p0):
        return jax.lax.dynamic_update_slice_in_dim(dst, src, p0, axis=0)

    smap = shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, "x", "y"), P(None, "x", "y"), P()),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(sh_3d, sh_3d, rep), out_shardings=sh_3d, donate_argnums=(0,),
    )


def _theta_even_partner_slots(
    *,
    q_frac: np.ndarray,
    gvecs_q: np.ndarray,
    sym,
) -> np.ndarray | None:
    """Return ``(ng,)`` int32 Theta-partner indices at TRS self-negative ``q``, or ``None``."""
    if sym is None or not bool(getattr(sym, "trs_allowed", False)):
        return None
    two_q = 2.0 * np.asarray(q_frac, dtype=np.float64)
    g2q = np.rint(two_q).astype(np.int64)
    if not np.allclose(two_q, g2q, atol=1.0e-7, rtol=0.0):
        return None
    ng = int(gvecs_q.shape[0])
    if ng == 0:
        return None
    gv = np.asarray(gvecs_q, dtype=np.int64)
    partner_gv = -gv - g2q[None, :]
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
        return None
    return order[pos].astype(np.int32)


def _maybe_project_theta_even_zeta_1q(
    zeta_1q: jax.Array,
    *,
    q_frac: np.ndarray,
    gvecs_q: np.ndarray,
    sym,
    mesh_xy: Mesh,
) -> jax.Array:
    """Apply Theta-even projection ``0.5 * (Z + Theta Z)`` at TRS self-negative q (e.g. Gamma)."""
    slots = _theta_even_partner_slots(q_frac=q_frac, gvecs_q=gvecs_q, sym=sym)
    if slots is None:
        return zeta_1q
    phases = np.ones(int(slots.shape[0]), dtype=np.complex128)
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
    zeta_1q: jax.Array | _HostZeta1Q,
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
    pole_batch_size: int | None = None,
    on_pole_batch=None,
    consume_v: bool = False,
    consume_wc0: bool = False,
    ng_pad_total: int | None = None,
    tail_pole_omega_ry: float | None = None,
) -> tuple[jax.Array | None, jax.Array | None, np.ndarray, np.ndarray]:
    """Project one q-point's G-space f-sum-rule HL-PPM onto ``K`` shared ISDF poles + ``W_st``.

    Uses full 2D ``('x', 'y')`` sharding for both ``S_IJ`` and ``T_I^{(p)}``, upper-triangle
    ``J >= I`` Hermiticity (2x fewer tiles), batched pole GEMMs & collectives, hoisted
    ``O(N_mu^2)`` outer contractions, room-sized pole batches ``K_blk`` (down to 1), and
    either device-resident ``zeta`` or host-streamed :class:`_HostZeta1Q` (``O(N_G^0)`` HBM).

    When ``tail_pole_omega_ry`` is supplied (exact full-cutoff hybrid mode), ``zeta_1q`` /
    ``gvecs_q`` carry the core sphere (``|q+G|^2 <= E_core``) while ``V_1q`` and ``Wc0_1q``
    carry the full wavefunction cutoff; the exact full-cutoff complement
    ``Delta W_c^tail(q, 0) = V_full chi^mu V_full - V_core chi^mu V_core`` is projected onto
    the shared pole grid at ``tail_pole_omega_ry`` so the full-cutoff static interaction
    ``W_0 - V`` is preserved to machine precision.

    When ``on_pole_batch`` is supplied, invokes ``on_pole_batch(p0, p1, R_blk, Wst_or_None)``
    as each pole batch finishes (allowing immediate spill + ``.delete()`` so peak HBM stays
    ``<= (K_blk + 3) * M``) and returns ``(None, None, pole_wt, stats)``.
    """
    from gw.epsmat_export import coulomb_whitener, response, whitened_correlation

    rep = NamedSharding(mesh_xy, P())
    K = int(len(w_nodes_ry))
    mu_pad = int(V_1q.shape[1])
    ng_act = int(gvecs_q.shape[0])
    inv_code = invalid_mode_code(invalid_mode)
    has_tail = (tail_pole_omega_ry is not None) and (float(tail_pole_omega_ry) > 0.0)

    # 1. Recover chi^mu(q) = V^+ Wc0 V^+ = B K B^H on 2D square-mesh face.
    B_whit, _ = coulomb_whitener(V_1q, rcond=float(v_rcond), plan=eigh_op)
    if (not has_tail) and consume_v and isinstance(V_1q, jax.Array) and not V_1q.is_deleted():
        V_1q.delete()
    K_w = whitened_correlation(Wc0_1q, B_whit, mesh=mesh_xy)
    if consume_wc0 and isinstance(Wc0_1q, jax.Array) and not Wc0_1q.is_deleted():
        Wc0_1q.delete()
    chi_mu = response(B_whit, K_w, mesh=mesh_xy)
    for _tmp in (B_whit, K_w):
        if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
            _tmp.delete()
    del B_whit, K_w

    # 2. Pole batching width and G-tile size.
    k_blk = K if pole_batch_size is None else max(1, min(K, int(pole_batch_size)))
    B_G = int(
        choose_g_tile_size(ng_act, mu_pad, mesh_xy, k_blk=k_blk)
        if g_tile_size is None else g_tile_size
    )
    n_tiles_q = max(1, (ng_act + B_G - 1) // B_G)
    ng_pad_q = n_tiles_q * B_G
    is_host_zeta = isinstance(zeta_1q, _HostZeta1Q)
    ng_buf = int(ng_pad_total) if ng_pad_total is not None else ng_pad_q
    if is_host_zeta:
        ng_buf = max(ng_buf, ng_pad_q, int(zeta_1q.ng_pad))
    else:
        ng_buf = max(ng_buf, ng_pad_q)

    gvecs_pad = np.zeros((ng_buf, 3), dtype=np.int32)
    gvecs_pad[:ng_act] = np.asarray(gvecs_q, dtype=np.int32)
    q_f = np.asarray(q_frac, dtype=np.float64).reshape(3)
    bmat = np.asarray(bvec, dtype=np.float64).reshape(3, 3)
    qG_pad = np.zeros((ng_buf, 3), dtype=np.float64)
    qG_pad[:ng_act] = (q_f[None, :] + gvecs_pad[:ng_act]) @ bmat
    qG2_pad = np.sum(qG_pad * qG_pad, axis=1)
    v_pad = np.zeros(ng_buf, dtype=np.float64)
    v_pad[:ng_act] = np.asarray(v_q, dtype=np.float64)
    live_pad = np.zeros(ng_buf, dtype=bool)
    live_pad[:ng_act] = (qG2_pad[:ng_act] > 1.0e-12) & (v_pad[:ng_act] > 0.0)

    owns_zeta_work = False
    zeta_work = zeta_1q
    if (not is_host_zeta) and (ng_buf != int(zeta_1q.shape[2])):
        slots_pad = np.full(ng_buf, int(zeta_1q.shape[2]), dtype=np.int32)
        slots_pad[:ng_act] = np.arange(ng_act, dtype=np.int32)
        mask_g_pad = np.zeros(ng_buf, dtype=bool)
        mask_g_pad[:ng_act] = True
        zeta_work = _get_pad_filter_zeta_program(mesh_xy, ng_buf)(
            zeta_1q,
            device_put_process_local(slots_pad, rep),
            device_put_process_local(mask_g_pad, rep),
        )
        owns_zeta_work = True

    w_nodes_dev = device_put_process_local(np.ascontiguousarray(w_nodes_ry, dtype=np.float64), rep)
    log_w_dev = device_put_process_local(
        np.ascontiguousarray(np.log(w_nodes_ry), dtype=np.float64), rep
    )
    vol_dev = device_put_process_local_cached(np.float64(cell_volume), rep)
    fb_dev = device_put_process_local_cached(np.float64(fallback_omega), rep)
    mask_dev = device_put_process_local(np.asarray(mu_active_mask, dtype=bool), rep)
    n_tiles_dev = device_put_process_local_cached(np.int32(n_tiles_q), rep)

    gvecs_dev = device_put_process_local(gvecs_pad, rep)
    qG_dev = device_put_process_local(qG_pad, rep)
    v_dev = device_put_process_local(v_pad, rep)
    live_dev = device_put_process_local(live_pad, rep)
    if is_host_zeta:
        flag_false = device_put_process_local_cached(np.bool_(False), rep)
        flag_true = device_put_process_local_cached(np.bool_(True), rep)
        prep_row_host = _get_prepare_row_tile_host_program(mesh_xy)

    # 3. Exact full-cutoff tail complement (only when core < full sphere).
    #    Computed BEFORE the pole-batch loop so V_1q is freed before any pole batch runs.
    delta_tail_2d = None
    tail_norm = 0.0
    tail_idx = 0
    tail_wlo = 0.0
    tail_whi = 0.0
    tail_cst = 0.0
    if has_tail:
        tail_idx, tail_wlo, tail_whi, tail_cst = _tail_pole_weights_scalar(
            float(tail_pole_omega_ry), w_nodes_ry,
        )
        if not is_host_zeta:
            V_core_1q = _get_v_core_1q_program(mesh_xy, B_G)(
                zeta_work, v_dev, n_tiles_dev, mask_dev,
            )
        else:
            V_core_acc = _get_zero_v_core_1q_program(mesh_xy, mu_pad)()
            v_tile_prog = _get_v_core_tile_host_program(mesh_xy, B_G)
            for i_tile in range(n_tiles_q):
                gi0 = i_tile * B_G
                gi0_dev = device_put_process_local_cached(np.int32(gi0), rep)
                Z_I_xy = zeta_work.tile_xy(gi0, B_G)
                try:
                    V_core_acc = v_tile_prog(Z_I_xy, v_dev, gi0_dev, V_core_acc)
                finally:
                    if isinstance(Z_I_xy, jax.Array) and not Z_I_xy.is_deleted():
                        Z_I_xy.delete()
                    del Z_I_xy
            V_core_1q = _get_herm_mask_face_program(mesh_xy, scale=0.5)(V_core_acc, mask_dev)
        delta_tail_2d, tail_norm = _compute_tail_complement_1q(
            V_full_1q=V_1q,
            V_core_1q=V_core_1q,
            chi_mu_1q=chi_mu,
            mask_dev=mask_dev,
            mesh_xy=mesh_xy,
            consume_v_full=consume_v,
        )
        add_tail_pole = _get_add_scaled_pole_program(mesh_xy)
        add_tail_wst = _get_add_scaled_wst_program(mesh_xy)

    pole_wt_total = np.zeros(K, dtype=np.float64)
    stats_total = np.zeros(3, dtype=np.int64)
    R_full_ret = None
    Wst_full_ret = None
    if on_pole_batch is None and k_blk < K:
        R_full_ret, _ = _get_zero_1q_acc_program(mesh_xy, K, mu_pad, compute_static=False)()
        upd_pole = _get_update_pole_batch_program(mesh_xy)

    try:
        for b_idx, p0 in enumerate(range(0, K, k_blk)):
            p1 = min(K, p0 + k_blk)
            w_b = p1 - p0
            p_chunk = _choose_pole_chunk_size(w_b, B_G, mu_pad, mesh_xy)
            do_static = (b_idx == 0)
            do_stats = (b_idx == 0)
            p_start_dev = device_put_process_local_cached(np.int32(p0), rep)

            R_acc, Wst_acc = _get_zero_1q_acc_program(
                mesh_xy, w_b, mu_pad, compute_static=do_static,
            )()
            pole_wt_acc = device_put_process_local(np.zeros(w_b, dtype=np.float64), rep)
            stats_acc = device_put_process_local(np.zeros(3, dtype=np.int64), rep)

            if not is_host_zeta:
                proc_i = _get_process_i_tile_program(
                    mesh_xy, B_G, K, w_b, p_chunk, inv_code, do_static, do_stats,
                )
                for i_tile in range(n_tiles_q):
                    i_dev = device_put_process_local_cached(np.int32(i_tile), rep)
                    R_acc, Wst_acc, pole_wt_acc, stats_acc = proc_i(
                        zeta_work, chi_mu,
                        gvecs_dev, qG_dev, v_dev, live_dev,
                        rho_G_box, w_nodes_dev, log_w_dev,
                        vol_dev, fb_dev,
                        i_dev, n_tiles_dev, p_start_dev,
                        R_acc, Wst_acc, pole_wt_acc, stats_acc,
                    )
            else:
                accum_t_host = _get_accum_t_tile_host_program(
                    mesh_xy, B_G, K, w_b, p_chunk, inv_code, do_static, do_stats,
                )
                contract_i_host = _get_contract_i_tile_host_program(
                    mesh_xy, w_b, p_chunk, do_static,
                )
                zero_t = _get_zero_t_tile_program(mesh_xy, w_b, B_G, mu_pad, do_static)
                for i_tile in range(n_tiles_q):
                    gi0 = i_tile * B_G
                    gi0_dev = device_put_process_local_cached(np.int32(gi0), rep)
                    Z_I_xy = zeta_work.tile_xy(gi0, B_G)
                    Z_I_x, A_I_xy = prep_row_host(Z_I_xy, chi_mu)
                    T_p_xy, T_st_xy, pw_i = zero_t()
                    try:
                        for j_tile in range(i_tile, n_tiles_q):
                            gj0 = j_tile * B_G
                            if j_tile == i_tile:
                                Z_J_xy = Z_I_xy
                                gj0_dev = gi0_dev
                                diag_flag = flag_true
                            else:
                                Z_J_xy = zeta_work.tile_xy(gj0, B_G)
                                gj0_dev = device_put_process_local_cached(np.int32(gj0), rep)
                                diag_flag = flag_false
                            try:
                                T_p_xy, T_st_xy, pw_i, stats_acc = accum_t_host(
                                    A_I_xy, Z_J_xy,
                                    gvecs_dev, qG_dev, v_dev, live_dev, gi0_dev, gj0_dev,
                                    rho_G_box, w_nodes_dev, log_w_dev,
                                    vol_dev, fb_dev, diag_flag, p_start_dev,
                                    T_p_xy, T_st_xy, pw_i, stats_acc,
                                )
                            finally:
                                if j_tile != i_tile:
                                    if isinstance(Z_J_xy, jax.Array) and not Z_J_xy.is_deleted():
                                        Z_J_xy.delete()
                                    del Z_J_xy
                        R_acc, Wst_acc, pole_wt_acc = contract_i_host(
                            Z_I_x, T_p_xy, T_st_xy, pw_i, R_acc, Wst_acc, pole_wt_acc,
                        )
                    finally:
                        for _tmp in (Z_I_xy, Z_I_x, A_I_xy, T_p_xy, T_st_xy, pw_i):
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
                        del Z_I_xy, Z_I_x, A_I_xy, T_p_xy, T_st_xy, pw_i

            R_fin, Wst_fin = _get_finalize_1q_program(mesh_xy, compute_static=do_static)(
                R_acc, Wst_acc, mask_dev,
            )
            if not do_static:
                if isinstance(Wst_fin, jax.Array) and not Wst_fin.is_deleted():
                    Wst_fin.delete()
                Wst_fin = None

            pw_np = np.asarray(jax.device_get(pole_wt_acc), dtype=np.float64)
            pole_wt_total[p0:p1] = pw_np
            if do_stats:
                stats_total = np.asarray(jax.device_get(stats_acc), dtype=np.int64)

            if delta_tail_2d is not None:
                if do_static and tail_cst != 0.0:
                    Wst_fin = add_tail_wst(
                        Wst_fin, delta_tail_2d,
                        device_put_process_local_cached(np.float64(tail_cst), rep),
                    )
                for p_target, c_target in ((tail_idx, tail_wlo), (tail_idx + 1, tail_whi)):
                    if c_target != 0.0 and p0 <= p_target < p1:
                        coeff = float(-0.5 * w_nodes_ry[p_target] * c_target)
                        R_fin = add_tail_pole(
                            R_fin, delta_tail_2d,
                            device_put_process_local_cached(np.int32(p_target - p0), rep),
                            device_put_process_local_cached(np.float64(coeff), rep),
                        )
                        pole_wt_total[p_target] += abs(coeff) * tail_norm

            if on_pole_batch is not None:
                on_pole_batch(p0, p1, R_fin, Wst_fin)
            elif k_blk < K:
                R_full_ret = upd_pole(
                    R_full_ret, R_fin, device_put_process_local_cached(np.int32(p0), rep),
                )
                if isinstance(R_fin, jax.Array) and not R_fin.is_deleted():
                    R_fin.delete()
                if do_static:
                    Wst_full_ret = Wst_fin
            else:
                R_full_ret = R_fin
                Wst_full_ret = Wst_fin

        return R_full_ret, Wst_full_ret, pole_wt_total, stats_total
    except BaseException:
        for _tmp in (R_full_ret, Wst_full_ret):
            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                _tmp.delete()
        raise
    finally:
        if isinstance(delta_tail_2d, jax.Array) and not delta_tail_2d.is_deleted():
            delta_tail_2d.delete()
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
    backing = getattr(v_source, "_source", None)
    if op.same_wedge(target_op):
        row = v_source.read_1q(int(iq), mesh_xy)
        return row, (row is not backing)
    if target_on_wedge and op.is_whole_zone():
        row = v_source.read_1q(int(target_full_rows[int(iq)]), mesh_xy)
        return row, (row is not backing)
    if (not target_on_wedge) and (not op.is_whole_zone()):
        from gw.screening import _unfold_1q_packed_row
        p_idx = int(op.irr_idx[int(iq)])
        row_p = v_source.read_1q(p_idx, mesh_xy)
        owns_p = row_p is not backing
        unfolded = _unfold_1q_packed_row(op, row_p, int(iq), p_idx, mesh_xy=mesh_xy)
        if owns_p and unfolded is not row_p and isinstance(row_p, jax.Array) and not row_p.is_deleted():
            row_p.delete()
        return unfolded, True
    raise ValueError(
        "build_hl_ppm_poles: V_q and W_static_q live on incompatible q-wedges."
    )


def _should_stage_shared_poles_on_host(
    *,
    n_poles: int,
    n_q: int,
    mu_pad: int,
    mesh_xy: Mesh,
    w0_is_staged: bool,
    pole_batch_size: int | None = None,
    force_stage_poles: bool = False,
    room_bytes: int | None = None,
    stage_plan=None,
) -> bool:
    """True when storing ``(K, n_q, mu_pad, mu_pad)`` resident on device would risk HBM OOM."""
    if force_stage_poles or w0_is_staged:
        return True
    if pole_batch_size is not None and int(pole_batch_size) < int(n_poles):
        return True
    if disk_q_spill_policy() == "on":
        return True
    ranks = max(1, int(mesh_xy.devices.size))
    is_accel = any(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices)
    if not is_accel:
        return False
    from common.stage_plan import resolve_room
    room, _ = resolve_room("hl_ppm shared poles", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes, shared=True)
    if room <= 0:
        return True
    total_bytes = float(n_poles + 1) * float(n_q) * float(mu_pad * mu_pad * 16) / float(ranks)
    return total_bytes > 0.30 * float(room)


def _load_zeta_1q_host(
    z_reader,
    *,
    is_live_zeta_g: bool,
    zq: int,
    slots_q: np.ndarray,
    theta_partner: np.ndarray | None,
    mu_pad: int,
    ng_pad_q: int,
    B_G: int,
    mesh_xy: Mesh,
    mu_basis,
    need_pack_disk_zeta: bool,
    room_bytes: int | None = None,
) -> _HostZeta1Q:
    """Load, filter, Theta-symmetrize, and pad one q-point's zeta directly into ``_HostZeta1Q``."""
    ng_act = int(slots_q.size)
    sh_xy = NamedSharding(mesh_xy, P(None, ("x", "y")))
    devs = list(sh_xy.addressable_devices)
    ranks = max(1, int(mesh_xy.devices.size))
    mu_per_rank = int(mu_pad) // ranks

    if is_live_zeta_g:
        params = inspect.signature(z_reader.materialize_1q_zeta).parameters
        extra_kw = {"room_bytes": int(room_bytes)} if (room_bytes is not None and "room_bytes" in params) else {}
        if "to_host" in params:
            raw_shards = z_reader.materialize_1q_zeta(zq, to_host=True, **extra_kw)
        else:
            z_dev = z_reader.materialize_1q_zeta(zq, **extra_kw)
            raw_shards = {
                sh.device: np.asarray(jax.device_get(sh.data), dtype=np.complex128)[0]
                for sh in z_dev.addressable_shards
            }
            if isinstance(z_dev, jax.Array) and not z_dev.is_deleted():
                z_dev.delete()
            del z_dev
        out_shards: dict = {}
        for dev in devs:
            raw_d = raw_shards.pop(dev)
            z_t = np.zeros((int(ng_pad_q), mu_per_rank), dtype=np.complex128, order="C")
            if ng_act > 0:
                z_t[:ng_act, :] = raw_d[:, slots_q].T
                if theta_partner is not None:
                    z_t[:ng_act, :] = 0.5 * (z_t[:ng_act, :] + np.conj(z_t[theta_partner, :]))
            out_shards[dev] = z_t
            del raw_d
        return _HostZeta1Q(out_shards, mu_pad=mu_pad, ng_pad=ng_pad_q, mesh_xy=mesh_xy)

    # Disk ZetaLoader: stream bounded G-chunks to host so peak GPU HBM stays O(N_G^0).
    out_shards = {
        dev: np.zeros((int(ng_pad_q), mu_per_rank), dtype=np.complex128, order="C")
        for dev in devs
    }
    if ng_act == 0:
        return _HostZeta1Q(out_shards, mu_pad=mu_pad, ng_pad=ng_pad_q, mesh_xy=mesh_xy)

    has_slab_io = (
        hasattr(z_reader, "slab_io")
        and hasattr(z_reader, "_zeta_dataset_name")
        and hasattr(z_reader, "n_G_sph_disk")
    )
    if has_slab_io:
        ng_disk = int(z_reader.n_G_sph_disk)
        g_chunk = max(int(B_G) * 4, 2048)
        g_hi = min(ng_disk, int(slots_q.max()) + 1)
        for g0 in range(0, g_hi, g_chunk):
            g1 = min(g_hi, g0 + g_chunk)
            in_blk = (slots_q >= g0) & (slots_q < g1)
            if not np.any(in_blk):
                continue
            dst_pos = np.flatnonzero(in_blk)
            loc_col = (slots_q[dst_pos] - g0).astype(np.intp)
            chunk = z_reader.slab_io.read_slab(
                z_reader._zeta_dataset_name,
                shape=(1, int(mu_pad), int(g1 - g0)),
                dtype=np.complex128,
                offset=(int(zq), 0, int(g0)),
                mesh=mesh_xy,
                partition_spec=P(None, ("x", "y"), None),
            )
            if need_pack_disk_zeta:
                chunk = mu_basis.pack_axis(
                    chunk, 1, spec=P(None, ("x", "y"), None), consume=True,
                )
            try:
                for sh in chunk.addressable_shards:
                    arr_d = np.asarray(jax.device_get(sh.data), dtype=np.complex128)[0]
                    out_shards[sh.device][dst_pos, :] = arr_d[:, loc_col].T
                    del arr_d
            finally:
                if isinstance(chunk, jax.Array) and not chunk.is_deleted():
                    chunk.delete()
                del chunk
    else:
        zeta_raw = z_reader.read_zeta_G_slab(
            q_offset=zq, q_count=1, mu_offset=0, mu_count=mu_pad, mesh=mesh_xy,
        )
        if need_pack_disk_zeta:
            zeta_raw = mu_basis.pack_axis(
                zeta_raw, 1, spec=P(None, ("x", "y"), None), consume=True,
            )
        try:
            for sh in zeta_raw.addressable_shards:
                arr_d = np.asarray(jax.device_get(sh.data), dtype=np.complex128)[0]
                out_shards[sh.device][:ng_act, :] = arr_d[:, slots_q].T
                del arr_d
        finally:
            if isinstance(zeta_raw, jax.Array) and not zeta_raw.is_deleted():
                zeta_raw.delete()
            del zeta_raw

    if theta_partner is not None:
        for dev in devs:
            z_t = out_shards[dev]
            z_t[:ng_act, :] = 0.5 * (z_t[:ng_act, :] + np.conj(z_t[theta_partner, :]))
    return _HostZeta1Q(out_shards, mu_pad=mu_pad, ng_pad=ng_pad_q, mesh_xy=mesh_xy)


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
    max_pole_batch: int | None = None,
    force_stage_poles: bool = False,
    force_host_zeta: bool = False,
    g_tile_size: int | None = None,
    core_cutoff_ry: float | None = None,
    room_bytes: int | None = None,
    stage_plan=None,
):
    """Build true G-space f-sum-rule HL-PPM shared poles in ISDF space -> :class:`PPMBuildResult`.

    Streams strictly 1 IBZ q-point at a time using bounded ``B_G x B_G`` G-space tiles,
    full 2D square-mesh ``('x', 'y')`` sharding, room-sized pole batches ``K_blk``, and
    automatic host-streamed ``zeta`` (``O(N_G^0)``) + Tier-2/Tier-3 pole spilling so peak
    GPU HBM matches ``gn_ppm`` (``O(N_q^0), O(N_G^0), O(N_mu^2 / P)``).
    """
    from common.production_report import emit_milestone
    from common.progress import LoopProgress
    from common.q_sweep import allocate_q_spill_output, slice_face_q
    from gw.cohsex_sigma import interaction_operator
    from gw.compute_vcoul import compute_v_q_per_G
    from gw.epsmat_export import eigh_plan
    from gw.gw_init_vcoul import resolve_screened_coulomb_cutoff
    from gw.ppm_sigma import PPMBuildResult
    from gw.v_q_g_flat import v_head_fn_in_V
    from vcoul import CoulombGeometry

    t0_build = time.perf_counter()
    with timing.section("hl_ppm.build"):
        # 0. Compute ONE frozen StagePlan at HL-PPM stage entry and reuse across all substeps.
        from common.stage_plan import ensure_stage_plan, resolve_room
        entry_room_bytes, _bucketed_room_cap = resolve_room(
            "hl_ppm", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes, shared=True,
        )
        stage_plan = ensure_stage_plan(
            "hl_ppm", mesh_xy=mesh_xy, stage_plan=stage_plan,
            room_bytes=entry_room_bytes, host_budget_override=0,
        )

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
        owns_rho_G = rho_G_box is None
        with timing.section("hl_ppm.rho_G"):
            if rho_G_box is None:
                rho_G_box = compute_valence_rho_G_box(
                    wfn, sym, meta, mesh_xy,
                    config=config, occupation_state=occupation_state, U_qp=U_qp,
                    room_bytes=_bucketed_room_cap,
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

        _is_accel_hl = any(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices)
        K_blk = choose_hl_pole_batch_size(
            K, mu_pad, mesh_xy, room_bytes=(_bucketed_room_cap if _is_accel_hl else None), max_pole_batch=max_pole_batch,
        )
        w0_is_staged = bool(is_host_spill(W0_aligned))
        stage_poles = _should_stage_shared_poles_on_host(
            n_poles=K,
            n_q=n_q,
            mu_pad=mu_pad,
            mesh_xy=mesh_xy,
            w0_is_staged=w0_is_staged,
            pole_batch_size=K_blk,
            force_stage_poles=force_stage_poles,
            stage_plan=stage_plan,
        )
        face_sh = NamedSharding(mesh_xy, P(None, "x", "y"))

        zeta_ctx, is_live_zeta_g = _open_hl_zeta_reader(zeta_source, meta=meta, mesh_xy=mesh_xy)

        R_spills = None
        Wst_spill = None
        R_res_4d = None
        Wst_res_3d = None
        if stage_poles:
            ranks = max(1, int(mesh_xy.devices.size))
            one_pole_qm = float(n_q) * float(mu_pad * mu_pad * 16) / float(ranks)
            total_pole_qm = (K + 1) * one_pole_qm
            spill_hints = (W0_aligned, getattr(meta, "tmp_dir", None))
            # Resolve the spill tier ONCE upfront (1 MemAvailable probe + 1 collective
            # barrier) so all K pole stores and Wst_spill stay on the exact same tier.
            use_disk_poles: bool | None = None
            pole_scratch_dir: str | None = None
            R_spills = []
            try:
                for p_i in range(K):
                    sp = allocate_q_spill_output(
                        (n_q, mu_pad, mu_pad), np.complex128, face_sh,
                        qm_bytes=total_pole_qm,
                        force_disk=use_disk_poles,
                        scratch_dir=pole_scratch_dir,
                        source_hint=spill_hints,
                        tag=f"hl_ppm_r_{p_i}",
                    )
                    if use_disk_poles is None:
                        use_disk_poles = bool(is_disk_spill(sp))
                        if use_disk_poles:
                            from common.collectives import resolve_scratch_dir
                            pole_scratch_dir = resolve_scratch_dir(*spill_hints)
                    R_spills.append(sp)
                Wst_spill = allocate_q_spill_output(
                    (n_q, mu_pad, mu_pad), np.complex128, face_sh,
                    qm_bytes=total_pole_qm,
                    force_disk=use_disk_poles,
                    scratch_dir=pole_scratch_dir,
                    source_hint=spill_hints,
                    tag="hl_ppm_wst",
                )
            except BaseException:
                for sp in R_spills:
                    release_host_spill(sp)
                if Wst_spill is not None:
                    release_host_spill(Wst_spill)
                raise
        else:
            R_res_4d, Wst_res_3d = _get_zero_hl_resident_outputs_program(
                mesh_xy, K, n_q, mu_pad,
            )()
            upd_4d_q = _get_update_4d_q_slice_program(mesh_xy)
            upd_3d_q = _get_update_3d_q_slice_program(mesh_xy)

        pole_wt_total = np.zeros(K, dtype=np.float64)
        stats_total = np.zeros(3, dtype=np.int64)
        use_host_zeta = False
        max_ng_act = 1
        B_G = 1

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

                # Inspect full active G spheres first, then decide whether to apply the
                # exact full-cutoff core+tail hybrid (E_core = 20 Ry + exact complement
                # V_full chi^mu V_full - V_core chi^mu V_core at w_tail = sqrt(E_core*ecut)).
                raw_gvecs_q: list[np.ndarray] = []
                raw_qG2_q: list[np.ndarray] = []
                max_ng_full = 0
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
                    raw_gvecs_q.append(gv_raw)
                    raw_qG2_q.append(qG2)
                    max_ng_full = max(max_ng_full, int(np.count_nonzero(qG2 <= (ecut_hl_ry + 1.0e-10))))

                if core_cutoff_ry is None:
                    use_hybrid_tail = (
                        (ecut_hl_ry > HL_PPM_CORE_CUTOFF_RY + 1.0e-6)
                        and (max_ng_full > HL_PPM_HYBRID_MIN_NG)
                    )
                    e_core_eff = HL_PPM_CORE_CUTOFF_RY if use_hybrid_tail else ecut_hl_ry
                else:
                    cc = float(core_cutoff_ry)
                    use_hybrid_tail = (cc > 0.0) and (cc < ecut_hl_ry - 1.0e-6)
                    e_core_eff = cc if use_hybrid_tail else ecut_hl_ry
                w_tail_ry = math.sqrt(e_core_eff * ecut_hl_ry) if use_hybrid_tail else None

                q_gvecs_all: list[np.ndarray] = []
                q_slots_all: list[np.ndarray] = []
                q_v_all: list[np.ndarray] = []
                q_has_tail: list[bool] = []
                for iq in range(n_q):
                    gv_raw = raw_gvecs_q[iq]
                    qG2 = raw_qG2_q[iq]
                    q_f = q_frac_list[iq]
                    n_full_q = int(np.count_nonzero(qG2 <= (ecut_hl_ry + 1.0e-10)))
                    keep_g = qG2 <= (e_core_eff + 1.0e-10)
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
                    q_has_tail.append(bool(use_hybrid_tail and (int(slots_q.size) < n_full_q)))
                    max_ng_act = max(max_ng_act, int(gv_act.shape[0]))
                del raw_gvecs_q, raw_qG2_q

                B_G = int(
                    choose_g_tile_size(max_ng_act, mu_pad, mesh_xy, k_blk=K_blk)
                    if g_tile_size is None else g_tile_size
                )
                max_n_tiles = max(1, (max_ng_act + B_G - 1) // B_G)
                max_ng_pad = max_n_tiles * B_G
                use_host_zeta = _should_stream_zeta_from_host(
                    max_ng_pad, mu_pad, mesh_xy, stage_plan=stage_plan, force_host_zeta=force_host_zeta,
                )
                _live_zeta_kw = (
                    {"room_bytes": entry_room_bytes}
                    if (is_live_zeta_g and "room_bytes" in inspect.signature(z_reader.materialize_1q_zeta).parameters)
                    else {}
                )

                tail_desc = (
                    f"core {max_ng_act}/{max_ng_full} (E_core={e_core_eff:.1f} Ry + "
                    f"exact {ecut_hl_ry:.1f} Ry complement @ w_tail={w_tail_ry:.1f} Ry)"
                    if use_hybrid_tail
                    else f"max_N_G={max_ng_act}, ecut={ecut_hl_ry:.2f} Ry"
                )
                log.info(
                    f"  HL-PPM (G-space f-sum -> ISDF): n_q={n_q} "
                    f"({'IBZ wedge' if on_wedge else 'full BZ'}), K={K} shared poles "
                    f"(batch={K_blk}) [{w_nodes_ry[0]:.3f}..{w_nodes_ry[-1]:.2f}] Ry, "
                    f"{tail_desc}, G-tile={B_G}, "
                    f"N_e={ne_from_rho:.4f}, staged={stage_poles}, host_zeta={use_host_zeta}"
                )

                rep = NamedSharding(mesh_xy, P())
                need_pack_disk_zeta = (
                    (not is_live_zeta_g)
                    and mu_basis is not None
                    and not getattr(mu_basis, "is_identity", False)
                )

                q_domain = "IBZ q" if on_wedge else "full-BZ q"
                prog = LoopProgress(
                    n_q,
                    title=f"HL-PPM G-space f-sum rule (K={K} shared poles)",
                    item_name=q_domain,
                    item_plural=q_domain,
                    max_updates=min(max(n_q, 1), 12),
                    quiet_single=True,
                )
                prog.start()

                try:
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

                        slots_q = q_slots_all[iq]
                        ng_act = int(slots_q.size)
                        n_tiles_q = max(1, (ng_act + B_G - 1) // B_G)
                        ng_pad_q = n_tiles_q * B_G
                        theta_partner = _theta_even_partner_slots(
                            q_frac=q_frac_list[iq], gvecs_q=q_gvecs_all[iq], sym=sym,
                        )

                        zeta_full_q = None
                        zeta_work_q = None
                        R_1q = None
                        Wst_1q = None
                        try:
                            if use_host_zeta:
                                zeta_work_q = _load_zeta_1q_host(
                                    z_reader,
                                    is_live_zeta_g=is_live_zeta_g,
                                    zq=zq,
                                    slots_q=slots_q,
                                    theta_partner=theta_partner,
                                    mu_pad=mu_pad,
                                    ng_pad_q=ng_pad_q,
                                    B_G=B_G,
                                    mesh_xy=mesh_xy,
                                    mu_basis=mu_basis,
                                    need_pack_disk_zeta=need_pack_disk_zeta,
                                    room_bytes=entry_room_bytes,
                                )
                            else:
                                if is_live_zeta_g:
                                    zeta_full_q = z_reader.materialize_1q_zeta(zq, **_live_zeta_kw)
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

                                raw_ng = int(zeta_full_q.shape[2])
                                # Single-pass fused filter + optional Theta-even + pad to max_ng_pad.
                                if (
                                    theta_partner is None
                                    and ng_act == raw_ng == max_ng_pad
                                    and np.array_equal(slots_q, np.arange(ng_act, dtype=np.int32))
                                ):
                                    zeta_work_q = zeta_full_q
                                    zeta_full_q = None
                                else:
                                    slots_pad = np.full(max_ng_pad, raw_ng, dtype=np.int32)
                                    slots_pad[:ng_act] = slots_q
                                    mask_pad = np.zeros(max_ng_pad, dtype=bool)
                                    mask_pad[:ng_act] = True
                                    if theta_partner is None:
                                        zeta_work_q = _get_pad_filter_zeta_program(mesh_xy, max_ng_pad)(
                                            zeta_full_q,
                                            device_put_process_local(slots_pad, rep),
                                            device_put_process_local(mask_pad, rep),
                                        )
                                    else:
                                        partner_pad = np.full(max_ng_pad, raw_ng, dtype=np.int32)
                                        partner_pad[:ng_act] = slots_q[theta_partner]
                                        zeta_work_q = _get_pad_filter_theta_zeta_program(mesh_xy, max_ng_pad)(
                                            zeta_full_q,
                                            device_put_process_local(slots_pad, rep),
                                            device_put_process_local(partner_pad, rep),
                                            device_put_process_local(mask_pad, rep),
                                        )
                                    if isinstance(zeta_full_q, jax.Array) and not zeta_full_q.is_deleted():
                                        zeta_full_q.delete()
                                    zeta_full_q = None

                            def _flush_pole_batch(p0: int, p1: int, R_blk, Wst_blk):
                                w_b = p1 - p0
                                if w_b == 1:
                                    write_q_host_slice(R_spills[p0], iq, R_blk, delete=True)
                                else:
                                    for p_loc, p_i in enumerate(range(p0, p1)):
                                        row_p = slice_face_q(R_blk, p_loc, 1, mesh_xy)
                                        write_q_host_slice(R_spills[p_i], iq, row_p, delete=True)
                                    if isinstance(R_blk, jax.Array) and not R_blk.is_deleted():
                                        R_blk.delete()
                                if Wst_blk is not None:
                                    w_exp = Wst_blk[None]
                                    write_q_host_slice(Wst_spill, iq, w_exp, delete=True)
                                    if isinstance(Wst_blk, jax.Array) and not Wst_blk.is_deleted():
                                        Wst_blk.delete()

                            R_1q, Wst_1q, pw_q, st_q = project_hl_ppm_1q_tiled(
                                V_1q=V_use_1q,
                                Wc0_1q=Wc0_1q,
                                zeta_1q=zeta_work_q,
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
                                pole_batch_size=K_blk,
                                on_pole_batch=(_flush_pole_batch if stage_poles else None),
                                consume_v=owns_v_use,
                                consume_wc0=True,
                                ng_pad_total=max_ng_pad,
                                tail_pole_omega_ry=(w_tail_ry if q_has_tail[iq] else None),
                            )
                            pole_wt_total += pw_q * float(q_stars[iq])
                            stats_total += st_q * int(q_stars[iq])

                            if not stage_poles:
                                iq_dev = device_put_process_local_cached(np.int32(iq), rep)
                                R_res_4d = upd_4d_q(R_res_4d, R_1q, iq_dev)
                                Wst_res_3d = upd_3d_q(Wst_res_3d, Wst_1q, iq_dev)
                                for _tmp in (R_1q, Wst_1q):
                                    if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                        _tmp.delete()
                                R_1q = Wst_1q = None

                            q_tot = int(st_q[0])
                            q_val_pct = 100.0 * float(st_q[1]) / float(max(q_tot, 1))
                            prog.step(
                                note=(
                                    f"q {iq + 1}/{n_q} · nG={ng_act} · "
                                    f"{n_tiles_q}x{n_tiles_q} tiles · valid {q_val_pct:.1f}%"
                                ),
                            )
                        finally:
                            if isinstance(zeta_work_q, _HostZeta1Q):
                                zeta_work_q.close()
                            for _tmp in (zeta_full_q, zeta_work_q, Wc0_1q, R_1q, Wst_1q):
                                if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                    _tmp.delete()
                            if owns_v_use and isinstance(V_use_1q, jax.Array) and not V_use_1q.is_deleted():
                                V_use_1q.delete()
                            if consume_static and is_host_spill(W0_aligned) and not is_disk_spill(W0_aligned):
                                if hasattr(W0_aligned, "release_q_slice"):
                                    W0_aligned.release_q_slice(iq)
                finally:
                    prog.finish()

            if stage_poles:
                for sp in R_spills:
                    if is_disk_spill(sp):
                        sp.flush(agree=True)
                if is_disk_spill(Wst_spill):
                    Wst_spill.flush(agree=True)
                shared_B_poles = R_spills
                shared_W_static_q = Wst_spill
                tier_str = (
                    "disk-spilled (QDiskSpill)"
                    if (R_spills and is_disk_spill(R_spills[0]))
                    else "host-spilled (QHostSpill)"
                )
            else:
                shared_B_poles = R_res_4d
                shared_W_static_q = Wst_res_3d
                R_res_4d = Wst_res_3d = None
                tier_str = "GPU-resident"

            n_tot, n_val, n_inv = (int(stats_total[0]), int(stats_total[1]), int(stats_total[2]))
            unfulfilled = float(n_inv) / float(max(n_tot, 1))
            pole_live = pole_wt_total > 0.0
            n_live = int(np.count_nonzero(pole_live))
            val_pct = 100.0 * float(n_val) / float(max(n_tot, 1))
            log.info(
                f"  HL-PPM G-space modes: valid={n_val}/{n_tot} ({val_pct:.1f}%), "
                f"invalid={n_inv} ({100.0 * unfulfilled:.1f}%, policy={invalid_mode}), "
                f"live shared poles={n_live}/{K}"
            )
            ms_details: list[tuple[str, str]] = [
                (
                    "poles",
                    f"K={K} shared poles ({n_live}/{K} live, batch={K_blk}), "
                    f"[{w_nodes_ry[0]:.3f}..{w_nodes_ry[-1]:.2f}] Ry",
                ),
                (
                    "modes",
                    f"valid {n_val}/{n_tot} ({val_pct:.1f}%), "
                    f"invalid {n_inv} ({100.0 * unfulfilled:.1f}%, policy={invalid_mode})",
                ),
                (
                    "tiling",
                    f"n_q={n_q} ({'IBZ' if on_wedge else 'full BZ'}), "
                    f"{tail_desc}, G-tile={B_G}",
                ),
                (
                    "storage",
                    f"poles {tier_str}; zeta {'host-streamed O(N_G^0)' if use_host_zeta else 'device-resident'}",
                ),
            ]
            if any(getattr(_d, "platform", "cpu") != "cpu" for _d in mesh_xy.local_devices):
                peak_b = max(
                    int((_d.memory_stats() or {}).get("peak_bytes_in_use", 0) or 0)
                    for _d in mesh_xy.local_devices
                )
                ms_details.append(("peak HBM", f"{peak_b / (1024.0 ** 3):.2f} GiB/GPU"))
            emit_milestone(
                "Built G-space HL-PPM f-sum-rule poles",
                elapsed_s=float(time.perf_counter() - t0_build),
                details=ms_details,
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
            for _arr in (R_res_4d, Wst_res_3d):
                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                    _arr.delete()
            raise
        finally:
            if owns_rho_G and isinstance(rho_G_box, jax.Array) and not rho_G_box.is_deleted():
                rho_G_box.delete()
