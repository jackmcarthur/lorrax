"""The dressed long-range channels of the static W, at every coarse q.

What the SR/LR W densifier (``bse.bse_densify``, srlr, the only W model)
needs from GW, computed beside the static Dyson solve because χ₀ exists only
there.  With the long-range channels L of ``vcoul.lr_channels`` (plane waves
q + G_a, kernel v_a = v(q+G_a)) and the ISDF rows

    F_aμ = ζ_q(μ, G_a)/√Ω,        V = V_b + Fᴴ diag(v) F,

the static W = (1 − Vχ)⁻¹V splits exactly at every q (Schur complement):

    W = J + F̃ᴴ D F̃,   J = (1 − V_b χ)⁻¹ V_b,   F̃ = F (1 − χV_b)⁻¹,
    P = F̃ χ Fᴴ,       D = [diag(1/v) − P]⁻¹ = (1 − diag(v) P)⁻¹ diag(v).

F̃ (n_L × N_μ) are the SR-dressed long-wavelength form factors and P (n_L × n_L)
the SR-dressed proper polarizability of the channels; D is the screened
long-range interaction (for one channel, D = v/(1 − vP), the screened head).
J is never formed.  With A = 1 − χV, A⁻¹ = 1 + χW and Woodbury on
1 − χV_b = A + χFᴴ diag(v) F,

    G = F + (Fχ) W,   Q = G (χFᴴ),   F̃ = (1 + Q diag(v))⁻¹ G,   P = (1 + Q diag(v))⁻¹ Q,

so the cost is three skinny products (n_L rows) against χ₀ and W, and χ₀'s
two are taken before the Dyson solve donates it.  At Γ the literal G = 0
channel has v = 0 (V(0) is the body), so it carries no LR term there.

Symmetry.  F̃ rows transform as ζ rows (one leg, with the channel's G and the
nonsymmorphic τ phase), and P as c_a c_b* P on the channel pair; the BSE
unfolds them through ``symmetry_maps``.  Files keep the canonical centroid
order; the restart group is ``W0_lr`` (``file_io.tagged_arrays.write_lr_channels_to_h5``).
"""
from __future__ import annotations

import os
from functools import lru_cache, partial

import numpy as np
from common.log import get_logger

log = get_logger(__name__)



# Pure-NumPy 2D-slab LR Gaussian-split parameters (kept identical to
# bse.vq_interp so gw never imports bse — tools/lint/test_layering.py).
VQ_LR_ALPHA = 0.30
VQ_LR_EPS_LR = 1e-8
VQ_LR_E_CUT_FIT = 1.0
VQ_LR_FIT_SHELL_FLOOR = 2
VQ_LR_FIT_FLOOR_MARGIN = 1e-6

_PENDING_ZETA_VQ_LR: dict | None = None


def deposit_zeta_vq_lr(payload: dict | None) -> None:
    """Deposit the 2D-slab low-G shell ``zeta_vq_lr`` payload for the restart writer."""
    global _PENDING_ZETA_VQ_LR
    _PENDING_ZETA_VQ_LR = payload


def peek_zeta_vq_lr() -> dict | None:
    """Return the pending ``zeta_vq_lr`` payload without clearing it."""
    return _PENDING_ZETA_VQ_LR


def take_zeta_vq_lr() -> dict | None:
    """Pop and return the pending ``zeta_vq_lr`` payload."""
    global _PENDING_ZETA_VQ_LR
    val = _PENDING_ZETA_VQ_LR
    _PENDING_ZETA_VQ_LR = None
    return val


def clear_zeta_vq_lr() -> None:
    """Release any pending ``zeta_vq_lr`` host spill."""
    global _PENDING_ZETA_VQ_LR
    val = _PENDING_ZETA_VQ_LR
    _PENDING_ZETA_VQ_LR = None
    if isinstance(val, dict) and val.get("zeta_spill") is not None:
        from common.collectives import release_host_spill
        release_host_spill(val["zeta_spill"])


def slab_shells(
    bvec,
    *,
    e_cut: float = VQ_LR_E_CUT_FIT,
    shell_floor: int = VQ_LR_FIT_SHELL_FLOOR,
) -> int:
    """|G_z| shells of the slab channel set: the vq_interp long-range criterion.

    Pure-NumPy single-owner implementation matching ``bse.vq_interp.lr_fit_degrees``
    (energy cutoff ``E_CUT_FIT = 1.0`` Ry with a two-shell floor) so ``gw`` never
    imports ``bse``.
    """
    e_cut_f = float(e_cut)
    if not e_cut_f > 0.0:
        raise ValueError(f"slab_shells: fit cutoff must be positive, got {e_cut}")
    b3 = float(np.linalg.norm(np.asarray(bvec, dtype=np.float64)[2]))
    e_eff = max(e_cut_f, (int(shell_floor) * b3) ** 2 * (1.0 + VQ_LR_FIT_FLOOR_MARGIN))
    return int(np.floor(np.sqrt(e_eff) / b3))


def slab_vq_lr_gset(
    bvec,
    *,
    q_irr_frac=None,
    q_full_frac=None,
    irr_idx=None,
    sym_idx=None,
    sym_matrices=None,
    n_sym_spatial: int | None = None,
    alpha: float = VQ_LR_ALPHA,
    eps_lr: float = VQ_LR_EPS_LR,
    e_cut_fit: float = VQ_LR_E_CUT_FIT,
) -> tuple[np.ndarray, int]:
    """Compute the 2D-slab low-G shell ``GS_closed`` ``(3, nG_lr)`` int32 and ``n_z``.

    Matches ``bse.vq_interp.lr_gset`` (13x13 slab BZ minimum over
    ``|q+G|^2 <= 4*alpha^2*ln(1/eps_lr)``) restricted to ``|G_z| <= n_z``,
    and when IBZ symmetry tables are supplied closes ``GS_fit`` under
    ``S_s^{-1}(q_full + G) - q_irr`` so IBZ-stored ``zeta_vq_lr`` can unfold
    every full-BZ q-row without ``zeta_q.h5``.
    """
    b_arr = np.asarray(bvec, dtype=np.float64)
    n_z = slab_shells(b_arr, e_cut=e_cut_fit)
    k2max = 4.0 * float(alpha) ** 2 * float(np.log(1.0 / float(eps_lr)))
    kmax = float(np.sqrt(k2max))
    nmax = [int(np.ceil(kmax / float(np.linalg.norm(b_arr[i])))) + 1 for i in range(3)]
    nmax[2] = min(nmax[2], int(n_z))
    gr = [np.arange(-n, n + 1, dtype=np.int64) for n in nmax]
    gx, gy, gz = np.meshgrid(*gr, indexing="ij")
    g_all = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=0)
    ts = np.linspace(-0.5, 0.5, 13, endpoint=False)
    min_k2 = np.full(g_all.shape[1], np.inf, dtype=np.float64)
    g_all_f = g_all.astype(np.float64)
    for tx in ts:
        for ty in ts:
            qf = np.array([tx, ty, 0.0], dtype=np.float64)
            k_cart = b_arr.T @ (qf[:, None] + g_all_f)
            min_k2 = np.minimum(min_k2, np.sum(k_cart * k_cart, axis=0))
    gs_fit = np.ascontiguousarray(g_all[:, min_k2 <= k2max], dtype=np.int64)
    if (
        q_irr_frac is None
        or q_full_frac is None
        or irr_idx is None
        or sym_idx is None
        or sym_matrices is None
        or n_sym_spatial is None
    ):
        return np.ascontiguousarray(gs_fit, dtype=np.int32), int(n_z)

    sym_mats = np.asarray(sym_matrices, dtype=np.int64)
    n_sp = int(n_sym_spatial)
    s_sp = sym_mats[:n_sp].transpose(0, 2, 1)
    s_all = np.concatenate([s_sp, -s_sp], axis=0)
    s_all_inv = np.rint(np.linalg.inv(s_all.astype(np.float64))).astype(np.int64)
    q_irr = np.asarray(q_irr_frac, dtype=np.float64)
    q_full = np.asarray(q_full_frac, dtype=np.float64)
    irr_a = np.asarray(irr_idx, dtype=np.int64)
    sym_a = np.asarray(sym_idx, dtype=np.int64)
    n_g0 = int(gs_fit.shape[1])
    gs_f = gs_fit.astype(np.float64)
    g_lut = {tuple(int(x) for x in gs_fit[:, g]): g for g in range(n_g0)}
    g_list = [gs_fit[:, g] for g in range(n_g0)]
    for q in range(int(q_full.shape[0])):
        p = int(irr_a[q])
        s = int(sym_a[q])
        if s < 0 or s >= int(s_all_inv.shape[0]):
            continue
        gp_f = (s_all_inv[s] @ (q_full[q][:, None] + gs_f)) - q_irr[p][:, None]
        gp = np.rint(gp_f).astype(np.int64)
        if gp.size and float(np.max(np.abs(gp_f - gp))) > 1e-8:
            continue
        for g in range(n_g0):
            gt = (int(gp[0, g]), int(gp[1, g]), int(gp[2, g]))
            if gt not in g_lut:
                g_lut[gt] = len(g_list)
                g_list.append(gp[:, g])
    gs_closed = (
        np.ascontiguousarray(np.stack(g_list, axis=1), dtype=np.int32)
        if g_list else np.zeros((3, 0), dtype=np.int32)
    )
    return gs_closed, int(n_z)


def slab_vq_lr_slots(gvec_components, gvec_lr, *, ngk_per_q=None) -> np.ndarray:
    """Map ``gvec_lr (3, nG_lr)`` to per-q sphere slot indices ``(n_q, nG_lr)`` int32 (``-1`` if absent)."""
    gcomp = np.asarray(gvec_components, dtype=np.int64)
    g_lr = np.asarray(gvec_lr, dtype=np.int64)
    n_q = int(gcomp.shape[0])
    n_g = int(g_lr.shape[1])
    ngk = (
        np.full(n_q, int(gcomp.shape[2]), dtype=np.int64)
        if ngk_per_q is None else np.asarray(ngk_per_q, dtype=np.int64)
    )
    cols = [tuple(int(x) for x in g_lr[:, j]) for j in range(n_g)]
    slots = np.full((n_q, n_g), -1, dtype=np.int32)
    for qi in range(n_q):
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(gcomp[qi, :, :int(ngk[qi])].T)}
        for j, gt in enumerate(cols):
            hit = lut.get(gt)
            if hit is not None:
                slots[qi, j] = int(hit)
    return slots


@lru_cache(maxsize=16)
def _extract_zeta_vq_lr_program(mesh_xy, carrier: int, n_rmu: int):
    """Cached local-only extractor from ``ZetaG.shell`` ``(Q, mu, n_shell)`` -> ``(Q, mu, nG_lr)``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    shell_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))
    idx_sh = NamedSharding(mesh_xy, P(None, None))
    out_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))

    @partial(jax.jit, in_shardings=(shell_sh, idx_sh, idx_sh), out_shardings=out_sh)
    def _extract(shell, cols_idx, valid_mask):
        gathered = jnp.take_along_axis(shell, cols_idx[:, None, :], axis=2)
        gathered = jnp.where(valid_mask[:, None, :], gathered, jnp.zeros((), gathered.dtype))
        if int(carrier) > int(n_rmu):
            mu_ok = jnp.arange(int(carrier), dtype=jnp.int32) < int(n_rmu)
            gathered = jnp.where(mu_ok[None, :, None], gathered, jnp.zeros((), gathered.dtype))
        return gathered

    return _extract


def capture_zeta_vq_lr(
    zeta_loader,
    *,
    vq_lr_slots: np.ndarray,
    gvec_lr: np.ndarray,
    q_frac: np.ndarray,
    bvec: np.ndarray,
    cell_volume: float,
    n_z: int,
    zeta_cutoff_ry: float,
    mesh_xy,
    adot: np.ndarray | None = None,
    alpha: float = VQ_LR_ALPHA,
    eps_lr: float = VQ_LR_EPS_LR,
    e_cut_fit: float = VQ_LR_E_CUT_FIT,
    q_storage: str | None = None,
):
    """Capture 2D-slab low-G shell ``zeta_vq_lr`` from ``ZetaG.shell`` and spill to host RAM (0 B GPU HBM)."""
    from common.collectives import device_put_process_local, spill_to_host
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.padding import padded_mu_extent

    shell = getattr(zeta_loader, "shell", None)
    shell_slots = getattr(zeta_loader, "shell_slots", None)
    if shell is None or shell_slots is None:
        return None
    q_arr = np.ascontiguousarray(q_frac, dtype=np.float64)
    g_arr = np.ascontiguousarray(gvec_lr, dtype=np.int32)
    sl_arr = np.asarray(vq_lr_slots, dtype=np.int32)
    n_q = int(q_arr.shape[0])
    n_g = int(g_arr.shape[1])
    if sl_arr.shape != (n_q, n_g):
        return None
    n_rmu = int(zeta_loader.n_rmu)
    carrier = int(padded_mu_extent(n_rmu, mesh_xy))
    if int(shell.shape[0]) != n_q or int(shell.shape[1]) != carrier:
        return None
    kept = np.asarray(shell_slots, dtype=np.int32)
    cols_idx = np.zeros((n_q, n_g), dtype=np.int32)
    valid_mask = np.zeros((n_q, n_g), dtype=bool)
    for qi in range(n_q):
        lut = {int(s): idx for idx, s in enumerate(kept[qi]) if int(s) >= 0}
        for j in range(n_g):
            s = int(sl_arr[qi, j])
            if s < 0:
                continue
            pos = lut.get(s)
            if pos is None:
                raise ValueError(
                    f"GATE zeta-mubatch-shell: vq_lr slot {s} at stored q {qi} "
                    f"was not kept in shell_slots."
                )
            cols_idx[qi, j] = int(pos)
            valid_mask[qi, j] = True
    cols_dev = device_put_process_local(cols_idx, NamedSharding(mesh_xy, P(None, None)))
    valid_dev = device_put_process_local(valid_mask, NamedSharding(mesh_xy, P(None, None)))
    z_dev = _extract_zeta_vq_lr_program(mesh_xy, carrier, n_rmu)(shell, cols_dev, valid_dev)
    b_arr = np.ascontiguousarray(bvec, dtype=np.float64)
    if adot is None:
        a_mat = 2.0 * np.pi * np.linalg.inv(b_arr).T
        adot_arr = np.ascontiguousarray(a_mat @ a_mat.T, dtype=np.float64)
    else:
        adot_arr = np.ascontiguousarray(adot, dtype=np.float64)
    payload = dict(
        zeta_spill=spill_to_host(z_dev),
        gvec=g_arr,
        q_frac=q_arr,
        alpha=float(alpha),
        eps_lr=float(eps_lr),
        e_cut_fit=float(e_cut_fit),
        n_z=int(n_z),
        bvec=b_arr,
        adot=adot_arr,
        cell_volume=float(cell_volume),
        zeta_cutoff_ry=float(zeta_cutoff_ry),
        n_rmu_logical=n_rmu,
        mesh_shape=(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])),
        device_ids=tuple(int(d.id) for d in np.asarray(mesh_xy.devices).flat),
    )
    if q_storage is not None:
        payload["q_storage"] = str(q_storage)
    deposit_zeta_vq_lr(payload)
    return payload


def capture_zeta_vq_lr_from_loader(
    zeta_loader,
    *,
    vq_lr_slots: np.ndarray,
    gvec_lr: np.ndarray,
    q_frac: np.ndarray,
    bvec: np.ndarray,
    cell_volume: float,
    n_z: int,
    zeta_cutoff_ry: float,
    mesh_xy,
    adot: np.ndarray | None = None,
    alpha: float = VQ_LR_ALPHA,
    eps_lr: float = VQ_LR_EPS_LR,
    e_cut_fit: float = VQ_LR_E_CUT_FIT,
    q_storage: str | None = None,
):
    """Capture 2D-slab low-G shell ``zeta_vq_lr`` from a disk ``ZetaLoader`` and spill to host RAM."""
    from common.collectives import device_put_process_tiles, spill_to_host
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.padding import padded_mu_extent

    if not hasattr(zeta_loader, "read_zeta_G_local"):
        return None
    q_arr = np.ascontiguousarray(q_frac, dtype=np.float64)
    g_arr = np.ascontiguousarray(gvec_lr, dtype=np.int32)
    sl_arr = np.asarray(vq_lr_slots, dtype=np.int32)
    n_q = int(q_arr.shape[0])
    n_g = int(g_arr.shape[1])
    if sl_arr.shape != (n_q, n_g):
        return None
    n_rmu = int(zeta_loader.n_rmu)
    carrier = int(padded_mu_extent(n_rmu, mesh_xy))
    per_q_reads = []
    for qi in range(n_q):
        valid_j = np.flatnonzero(sl_arr[qi] >= 0)
        if valid_j.size == 0:
            per_q_reads.append((valid_j, np.empty(0, dtype=np.int64), []))
            continue
        raw_slots = sl_arr[qi, valid_j]
        uniq_slots, inv = np.unique(raw_slots, return_inverse=True)
        per_q_reads.append((valid_j, inv, [int(s) for s in uniq_slots]))
    shape = (n_q, carrier, n_g)

    def _tile(index):
        mu = index[1]
        lo = int(mu.start or 0)
        hi = min(int(mu.stop or carrier), n_rmu)
        out_loc = np.zeros((n_q, int(mu.stop or carrier) - lo, n_g), dtype=np.complex128)
        if hi > lo:
            for qi, (valid_j, inv, uniq_list) in enumerate(per_q_reads):
                if not uniq_list:
                    continue
                blk = np.asarray(
                    zeta_loader.read_zeta_G_local((qi, slice(lo, hi), uniq_list)),
                    dtype=np.complex128,
                )
                out_loc[qi][:hi - lo, valid_j] = blk[:, inv]
        return out_loc[index[0], :, index[2]]

    z_dev = device_put_process_tiles(
        shape, NamedSharding(mesh_xy, P(None, ("x", "y"), None)), _tile
    )
    b_arr = np.ascontiguousarray(bvec, dtype=np.float64)
    if adot is None:
        a_mat = 2.0 * np.pi * np.linalg.inv(b_arr).T
        adot_arr = np.ascontiguousarray(a_mat @ a_mat.T, dtype=np.float64)
    else:
        adot_arr = np.ascontiguousarray(adot, dtype=np.float64)
    payload = dict(
        zeta_spill=spill_to_host(z_dev),
        gvec=g_arr,
        q_frac=q_arr,
        alpha=float(alpha),
        eps_lr=float(eps_lr),
        e_cut_fit=float(e_cut_fit),
        n_z=int(n_z),
        bvec=b_arr,
        adot=adot_arr,
        cell_volume=float(cell_volume),
        zeta_cutoff_ry=float(zeta_cutoff_ry),
        n_rmu_logical=n_rmu,
        mesh_shape=(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])),
        device_ids=tuple(int(d.id) for d in np.asarray(mesh_xy.devices).flat),
    )
    if q_storage is not None:
        payload["q_storage"] = str(q_storage)
    deposit_zeta_vq_lr(payload)
    return payload


def validate_scr_cutoff_above_lr_channels(q_frac, gvec_lr, bvec, scr_ry: float | None) -> None:
    """Refuse when any LR channel plane wave ``|q + G_a|^2`` exceeds ``screened_coulomb_cutoff``.

    Accepts ``gvec_lr`` in either canonical ``vcoul.lr_channels`` shape ``(n_q, n_L, 3)``
    or shared-shell shape ``(3, n_L)``.
    """
    if scr_ry is None:
        return
    q_arr = np.asarray(q_frac, dtype=np.float64)
    g_arr = np.asarray(gvec_lr, dtype=np.float64)
    b_arr = np.asarray(bvec, dtype=np.float64)
    if q_arr.size == 0 or g_arr.size == 0:
        return
    if g_arr.ndim == 2:
        if g_arr.shape[0] == 3 and g_arr.shape[1] != 3:
            g_3d = np.broadcast_to(g_arr.T[None, :, :], (q_arr.shape[0], g_arr.shape[1], 3))
        elif g_arr.shape[1] == 3 and g_arr.shape[0] != 3:
            g_3d = np.broadcast_to(g_arr[None, :, :], (q_arr.shape[0], g_arr.shape[0], 3))
        else:
            # (3, 3): canonical LORRAX 2D G-table convention is (3, n_L).
            g_3d = np.broadcast_to(g_arr.T[None, :, :], (q_arr.shape[0], g_arr.shape[1], 3))
    else:
        g_3d = g_arr
    q_plus_g = (q_arr[:, None, :] + g_3d) @ b_arr
    k2_ry = np.sum(q_plus_g * q_plus_g, axis=-1)
    max_ry = float(np.max(k2_ry))
    scr_f = float(scr_ry)
    if max_ry > scr_f + 1e-12:
        idx = np.unravel_index(int(np.argmax(k2_ry)), k2_ry.shape)
        g_bad = np.asarray(g_3d[idx[0], idx[1]], dtype=int).tolist()
        raise ValueError(
            f"GATE screened_coulomb_cutoff_below_lr_channels: got "
            f"screened_coulomb_cutoff = {scr_f:.6g} Ry < max LR channel "
            f"|q+G_a|^2 = {max_ry:.6g} Ry (at q_idx={int(idx[0])}, "
            f"channel={int(idx[1])}, G={g_bad}); "
            f"want screened_coulomb_cutoff >= {max_ry:.6g} Ry; "
            "why: Woodbury LR channel splitting requires every LR channel plane wave "
            "to be present in V_scr; fix: raise screened_coulomb_cutoff."
        )


def lr_channel_slots(
    q_frac,
    gvec_components,
    *,
    bvec,
    sys_dim: int,
    ngk_per_q=None,
    strict: bool = True,
):
    """Locate the ``vcoul.lr_channels`` sphere slot indices ``(n_q, n_L)`` in ``gvec_components``.

    Returns ``(slots, ch, n_z)`` where ``slots`` is ``(n_q, n_L)`` int32
    indexing axis 2 of ``gvec_components`` in ``ch.gvec`` order.  When
    ``strict=False`` and any channel G lies outside the stored sphere (or
    ``sys_dim`` is not 2/3), returns ``(None, ch, n_z)`` without raising.
    """
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import lr_channels

    sys_dim = int(sys_dim)
    if sys_dim not in (2, 3):
        return None, None, 0
    bvec_arr = np.asarray(bvec, dtype=np.float64)
    q_arr = np.asarray(q_frac, dtype=np.float64)
    gcomp = np.asarray(gvec_components, dtype=np.int64)
    n_z = slab_shells(bvec_arr) if sys_dim == 2 else 0
    ch = lr_channels(q_arr, bvec=bvec_arr, sys_dim=sys_dim, n_z=n_z)
    if gcomp.shape[0] != len(q_arr):
        if strict:
            raise ValueError(
                f"GATE lr_channel_q_rows: sphere table holds {gcomp.shape[0]} q "
                f"rows; want the solve's {len(q_arr)}; why: the channel rows "
                "would pair with another q's χ₀ and W.")
        return None, ch, n_z
    ngk = (np.full(len(q_arr), gcomp.shape[2], dtype=np.int64)
           if ngk_per_q is None else np.asarray(ngk_per_q, dtype=np.int64))
    n_L = int(ch.gvec.shape[1])
    slots_out = np.empty((len(q_arr), n_L), dtype=np.int32)
    for qi in range(len(q_arr)):
        lut = {tuple(g): i for i, g in enumerate(gcomp[qi, :, :int(ngk[qi])].T)}
        row_slots = [lut.get(tuple(int(x) for x in g)) for g in ch.gvec[qi]]
        if any(slot is None for slot in row_slots):
            if strict:
                raise ValueError(
                    f"GATE lr_channel_in_sphere: q {qi} channel G "
                    f"{ch.gvec[qi].tolist()} not all in the zeta sphere; "
                    "raise the zeta cutoff.")
            return None, ch, n_z
        slots_out[qi] = row_slots
    return slots_out, ch, n_z


@lru_cache(maxsize=16)
def _extract_bare_lr_program(mesh_xy, carrier: int, n_rmu: int):
    """Cached local-only extractor from ``ZetaG.shell`` ``(Q, mu, n_shell)`` -> ``(Q, n_L, mu)``."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    shell_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))
    idx_sh = NamedSharding(mesh_xy, P(None, None))
    rep_sh = NamedSharding(mesh_xy, P())
    row_sh = NamedSharding(mesh_xy, P(None, None, ("x", "y")))

    @partial(jax.jit, in_shardings=(shell_sh, idx_sh, rep_sh), out_shardings=row_sh)
    def _extract(shell, cols_idx, sqrt_vol):
        gathered = jnp.take_along_axis(shell, cols_idx[:, None, :], axis=2)
        F = jnp.transpose(gathered, (0, 2, 1))
        if int(carrier) > int(n_rmu):
            valid = jnp.arange(int(carrier), dtype=jnp.int32) < int(n_rmu)
            F = jnp.where(valid[None, None, :], F, jnp.zeros((), F.dtype))
        return F / sqrt_vol

    return _extract


def capture_bare_lr_channels(
    zeta_loader,
    *,
    q_frac,
    bvec,
    cell_volume: float,
    sys_dim: int,
    mesh_xy,
    lr_slots=None,
    lr_ch=None,
    n_z: int | None = None,
    centroid_md5: str | None = None,
    zeta_cutoff: float | None = None,
    wfn_id: str | None = None,
):
    """Capture canonical bare LR rows ``F = zeta(q, mu, G_a)/sqrt(Omega)`` from ``ZetaG.shell``.

    Immediately spills the tiny ``(Q, n_L, mu_pad)`` array to host RAM (0 B GPU
    HBM) and deposits it in :mod:`gw.restart_q_storage` so :func:`begin` works
    even when ``write_zeta_file = false``.
    """
    from common.collectives import device_put_process_local, spill_to_host
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.padding import padded_mu_extent
    from .restart_q_storage import deposit_bare_lr_channels

    shell = getattr(zeta_loader, "shell", None)
    if shell is None or int(sys_dim) not in (2, 3):
        return None
    q_arr = np.asarray(q_frac, dtype=np.float64)
    bvec_arr = np.asarray(bvec, dtype=np.float64)
    if lr_slots is None or lr_ch is None or n_z is None:
        lr_slots, lr_ch, n_z = lr_channel_slots(
            q_arr, zeta_loader.gvec_components,
            bvec=bvec_arr, sys_dim=sys_dim,
            ngk_per_q=getattr(zeta_loader, "ngk_per_q", None),
            strict=False,
        )
        if lr_slots is None or lr_ch is None:
            return None
    n_rmu = int(zeta_loader.n_rmu)
    carrier = int(padded_mu_extent(n_rmu, mesh_xy))
    if int(shell.shape[0]) != len(q_arr) or int(shell.shape[1]) != carrier:
        return None
    cols_idx = np.asarray(zeta_loader.head_columns(lr_slots), dtype=np.int32)
    cols_dev = device_put_process_local(cols_idx, NamedSharding(mesh_xy, P(None, None)))
    sqrt_vol_dev = device_put_process_local(
        np.float64(np.sqrt(float(cell_volume))), NamedSharding(mesh_xy, P())
    )
    F_dev = _extract_bare_lr_program(mesh_xy, carrier, n_rmu)(shell, cols_dev, sqrt_vol_dev)
    zcut_val = (
        float(zeta_cutoff) if zeta_cutoff is not None
        else (float(zeta_loader.zeta_cutoff_ry)
              if getattr(zeta_loader, "zeta_cutoff_ry", None) is not None else None)
    )
    payload = dict(
        F_spill=spill_to_host(F_dev),
        q_frac=np.ascontiguousarray(q_arr, dtype=np.float64),
        bvec=np.ascontiguousarray(bvec_arr, dtype=np.float64),
        cell_volume=float(cell_volume),
        sys_dim=int(sys_dim),
        n_z=int(n_z),
        gvec=np.ascontiguousarray(lr_ch.gvec, dtype=np.int32),
        n_rmu=n_rmu,
        mesh_shape=(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])),
        device_ids=tuple(int(d.id) for d in np.asarray(mesh_xy.devices).flat),
    )
    if centroid_md5:
        payload["centroid_md5"] = str(centroid_md5)
    if zcut_val is not None:
        payload["zeta_cutoff"] = float(zcut_val)
    if wfn_id:
        payload["wfn_id"] = str(wfn_id)
    deposit_bare_lr_channels(payload)
    return payload


def restore_channel_rows_from_bare(
    bare_payload: dict,
    q_frac,
    *,
    sys_dim: int,
    kgrid,
    mc_average_vcoul_body: bool,
    mesh_xy,
    room_bytes: int | None = None,
    stage_plan=None,
):
    """Restore ``(F, ch, n_z, head_kernel, n_rmu_logical)`` from an in-memory bare capture."""
    from common.collectives import restore_from_host
    from common.gpu_utils import device_budget_bytes
    from ffi import _services
    from lxkit import memory
    from .v_q_g_flat import v_head_fn_in_V

    _services.ensure_on_path()
    from vcoul import lr_channels

    bvec = np.asarray(bare_payload["bvec"], dtype=np.float64)
    cell_volume = float(bare_payload["cell_volume"])
    n_z = int(bare_payload["n_z"])
    n_rmu = int(bare_payload["n_rmu"])
    vfn = v_head_fn_in_V(
        mc_average_vcoul_body=mc_average_vcoul_body,
        sys_dim=sys_dim, kgrid=tuple(kgrid), bvec=bvec, cell_volume=cell_volume,
    )
    ch = lr_channels(
        q_frac, bvec=bvec, sys_dim=sys_dim, n_z=n_z,
        head_fn=None if vfn is None else (lambda K: cell_volume * vfn(K)),
    )
    if not np.array_equal(np.asarray(ch.gvec, dtype=np.int32), np.asarray(bare_payload["gvec"], dtype=np.int32)):
        raise ValueError(
            "GATE lr_channel_bare_mismatch: captured bare LR channel G vectors "
            "disagree with vcoul.lr_channels at screening time."
        )
    spill = bare_payload["F_spill"]
    device_budget_bytes()
    _admit_room = (
        int(stage_plan.entry_room_bytes)
        if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else memory.room(bucketed=False))
    )
    memory.admit("bare LR rows", (("owned centroid channels", memory.priced(
        0, "placed bare long-range rows", spread=16 * int(np.prod(spill.shape)),
        ranks=int(mesh_xy.size))),), _admit_room)
    F = restore_from_host(spill)
    return (F, ch, n_z, "point" if vfn is None else "minibz_average", n_rmu)


def _bare_lr_matches(
    bare_payload,
    *,
    q_frac,
    sys_dim: int,
    mesh_xy,
    n_rmu_expected=None,
    bvec_expected=None,
    cell_volume_expected: float | None = None,
    centroid_md5_expected: str | None = None,
    n_z_expected: int | None = None,
    zeta_cutoff_expected: float | None = None,
    wfn_id_expected: str | None = None,
) -> bool:
    """Whether an in-memory bare LR capture matches this screening solve's geometry and provenance."""
    if bare_payload is None:
        return False
    if int(bare_payload.get("sys_dim", -1)) != int(sys_dim):
        return False
    if n_rmu_expected is not None and int(bare_payload.get("n_rmu", -1)) != int(n_rmu_expected):
        return False
    if n_z_expected is not None and int(bare_payload.get("n_z", -1)) != int(n_z_expected):
        return False
    if bvec_expected is not None:
        bvec_cap = bare_payload.get("bvec")
        if bvec_cap is None or not np.allclose(
            np.asarray(bvec_cap, dtype=np.float64),
            np.asarray(bvec_expected, dtype=np.float64),
            rtol=1e-6, atol=1e-6,
        ):
            return False
    if cell_volume_expected is not None:
        vol_cap = bare_payload.get("cell_volume")
        if vol_cap is None or not np.isclose(
            float(vol_cap), float(cell_volume_expected), rtol=1e-6, atol=1e-6
        ):
            return False
    if centroid_md5_expected:
        cent_cap = bare_payload.get("centroid_md5")
        if cent_cap and str(cent_cap) != str(centroid_md5_expected):
            return False
    if zeta_cutoff_expected is not None:
        zcut_cap = bare_payload.get("zeta_cutoff")
        if zcut_cap is not None and abs(float(zcut_cap) - float(zeta_cutoff_expected)) > 1e-6:
            return False
    if wfn_id_expected:
        wfn_cap = bare_payload.get("wfn_id")
        if wfn_cap and str(wfn_cap) != str(wfn_id_expected):
            return False
    q_cap = np.asarray(bare_payload["q_frac"], dtype=np.float64)
    if q_cap.shape != q_frac.shape or not np.allclose(q_cap, q_frac, atol=1e-12, rtol=0.0):
        return False
    mesh_ids = tuple(int(d.id) for d in np.asarray(mesh_xy.devices).flat)
    mesh_shape = (int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"]))
    return (
        tuple(bare_payload.get("device_ids", ())) == mesh_ids
        and tuple(bare_payload.get("mesh_shape", ())) == mesh_shape
    )


def dress(F, Fchi, chiFh, FchiW, v):
    """The Woodbury form of the Schur split: ``(F̃, P)`` from three skinny products.

    Parameters
    ----------
    F : (n_q, n_L, N) complex
        Bare channel rows ζ_q(μ, G_a)/√Ω.
    Fchi, chiFh, FchiW : (n_q, n_L, N), (n_q, N, n_L), (n_q, n_L, N)
        F χ, χ Fᴴ and (F χ) W at the same q.
    v : (n_q, n_L) float
        Channel kernel v(q + G_a), Ry·bohr³.

    Returns
    -------
    Ft : (n_q, n_L, N) — F̃ = (1 + Q diag v)⁻¹ (F + FχW)
    P  : (n_q, n_L, n_L) — (1 + Q diag v)⁻¹ Q, Q = (F + FχW) χFᴴ; Hermitian
    """
    G = F + FchiW
    Q = G @ chiFh
    return _solve_dressed_rows(G, Q, v)


def _solve_dressed_rows(G, Q, v):
    """The small-channel Woodbury solve, independent of centroid ownership."""
    import jax.numpy as jnp
    A = jnp.eye(Q.shape[-1])[None] + Q * v[:, None, :]
    Ft = jnp.linalg.solve(A, G)
    P = jnp.linalg.solve(A, Q)
    return Ft, 0.5 * (P + jnp.conj(jnp.swapaxes(P, -1, -2)))


def read_channel_rows(zeta_path, q_frac, *, sys_dim, kgrid, mc_average_vcoul_body, mesh_xy,
                      centroid_lattice, room_bytes: int | None = None, stage_plan=None):
    """Bare channel rows F (n_q, n_L, n_rmu) in canonical order, and the channel table.

    Owned centroid hyperslabs of n_L columns per q from ``zeta_q_G`` (the q rows of
    the file are the solve's q list); a channel outside the stored sphere is
    a refusal, never a zero.  The lattice (blat·bvec) and Ω are the file's
    own mean-field header.  The channel kernel is the value V carries: the
    head slot takes ``v_q_g_flat.v_head_fn_in_V`` (the mini-BZ average on a
    3D ``mc_average_vcoul_body`` deck), so V_b = V − Fᴴ diag(v) F is V
    without those slots. F returns on the all-rank centroid carrier; physical
    extent is the fifth return value. No process constructs full host F.
    Returns ``(F, channels, n_z, head_kernel, n_rmu_logical)``.
    """
    from .v_q_g_flat import v_head_fn_in_V
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import lr_channels
    from zeta_loader import ZetaLoader

    with ZetaLoader(zeta_path, centroid_lattice=centroid_lattice) as zl:
        bvec = np.asarray(zl.bvec, dtype=np.float64) * float(zl.blat)
        cell_volume = float(zl.cell_volume)
        n_z = slab_shells(bvec) if int(sys_dim) == 2 else 0
        vfn = v_head_fn_in_V(mc_average_vcoul_body=mc_average_vcoul_body,
                             sys_dim=sys_dim, kgrid=tuple(kgrid), bvec=bvec,
                             cell_volume=cell_volume)
        ch = lr_channels(q_frac, bvec=bvec, sys_dim=sys_dim, n_z=n_z,
                         head_fn=None if vfn is None else (lambda K: cell_volume * vfn(K)))
        gcomp = np.asarray(zl.gvec_components, dtype=np.int64)
        ngk = np.asarray(zl.ngk_per_q, dtype=np.int64)
        n_rmu = int(zl.n_rmu)
        if gcomp.shape[0] != len(q_frac):
            raise ValueError(
                f"GATE lr_channel_q_rows: {zeta_path} holds {gcomp.shape[0]} q "
                f"rows; want the solve's {len(q_frac)}; why: the channel rows "
                "would pair with another q's χ₀ and W.")
        slots_by_q = []
        for qi in range(len(q_frac)):
            lut = {tuple(g): i for i, g in enumerate(gcomp[qi, :, :ngk[qi]].T)}
            slots = [lut.get(tuple(int(x) for x in g)) for g in ch.gvec[qi]]
            if any(slot is None for slot in slots):
                raise ValueError(
                    f"GATE lr_channel_in_sphere: q {qi} channel G "
                    f"{ch.gvec[qi].tolist()} not all in the zeta sphere; "
                    "raise the zeta cutoff.")
            order = np.argsort(slots)
            slots_by_q.append((order, list(np.asarray(slots)[order])))
        from common.collectives import agree_io_error, device_put_process_tiles
        from jax.sharding import NamedSharding, PartitionSpec as P
        from runtime.padding import padded_mu_extent
        carrier = padded_mu_extent(n_rmu, mesh_xy)
        shape = (len(q_frac), ch.gvec.shape[1], carrier)
        def tile(index):
            mu = index[-1]
            lo, hi = int(mu.start or 0), min(int(mu.stop or carrier), n_rmu)
            value = np.zeros((shape[0], shape[1], int(mu.stop or carrier)-lo), np.complex128)
            if hi > lo:
                for qi, (order, slots) in enumerate(slots_by_q):
                    block = zl.read_zeta_G_local((qi, slice(lo, hi), slots))
                    value[qi, order, :hi-lo] = np.asarray(block).T
            return value[index[:-1]]/np.sqrt(cell_volume)
        from common.gpu_utils import device_budget_bytes
        from lxkit import memory
        device_budget_bytes()
        _admit_room = (
            int(stage_plan.entry_room_bytes)
            if stage_plan is not None
            else (int(room_bytes) if room_bytes is not None else memory.room(bucketed=False))
        )
        memory.admit('bare LR rows', (('owned centroid channels', memory.priced(
            0, 'placed bare long-range rows', spread=16*int(np.prod(shape)),
            ranks=int(mesh_xy.size))),), _admit_room)
        F, error = None, None
        try:
            F = device_put_process_tiles(shape,
                NamedSharding(mesh_xy, P(None, None, ('x', 'y'))), tile)
        except Exception as exc:
            error = exc
        agree_io_error(error, path=zeta_path, stage='lr_channels.owned_channel_read')
    return (F, ch, n_z, "point" if vfn is None else "minibz_average", n_rmu)


_LR_COMPILED: dict = {}
_LR_COMPILED_MAX = 32


@lru_cache(maxsize=None)
def _lr_programs(mesh_xy):
    """Stationary-C skinny contractions (tiny O(n_L*mu) collectives) and Woodbury solve."""
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import cuda_lhs_jit
    from lxkit import ordered_psum, ordered_psum_scatter

    row = NamedSharding(mesh_xy, P(None, None, ('x', 'y')))
    column = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    row_yx = NamedSharding(mesh_xy, P(None, None, ('y', 'x')))
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])

    # Direct stationary-C skinny contractions keep the large (q, mu, mu) matrix
    # C untouched on P(None,'x','y') and only gather/scatter the O(n_L * mu)
    # channel rows — avoiding distrib_la.matmul's tiny output-tile panel loop
    # (thousands of NCCLs for n_L << mu) and eliminating n_L padding.
    @partial(
        shard_map,
        mesh=mesh_xy,
        in_specs=(row.spec, face.spec, P()),
        out_specs=row_yx.spec,
        check_vma=False,
    )
    def _left_body(f_loc, c_loc, p_loc):
        # f_loc is sharded on ('x','y'); gathering 'y' aligns axis 2 with c_loc's 'x' rows.
        f_x = jax.lax.all_gather(f_loc, 'y', axis=2, tiled=True) if py > 1 else f_loc
        part = jnp.matmul(f_x, c_loc)
        out_yx = ordered_psum_scatter(part, 'x', scatter_dimension=2, tiled=True) if px > 1 else part
        return p_loc * out_yx

    def left(f, c, p):
        out = _left_body(f, c, p)
        return jax.lax.with_sharding_constraint(out, row) if (px > 1 or py > 1) else out

    @partial(
        shard_map,
        mesh=mesh_xy,
        in_specs=(face.spec, row_yx.spec, P()),
        out_specs=column.spec,
        check_vma=False,
    )
    def _right_body(c_loc, f_yx_loc, p_loc):
        # f_yx_loc is sharded on ('y','x'); gathering 'x' aligns axis 2 with c_loc's 'y' cols.
        f_y = jax.lax.all_gather(f_yx_loc, 'x', axis=2, tiled=True) if px > 1 else f_yx_loc
        part = jnp.matmul(c_loc, jnp.swapaxes(jnp.conj(f_y), -1, -2))
        out_xy = ordered_psum_scatter(part, 'y', scatter_dimension=1, tiled=True) if py > 1 else part
        return p_loc * out_xy

    def right(c, f, p):
        f_yx = jax.lax.with_sharding_constraint(f, row_yx) if (px > 1 or py > 1) else f
        return _right_body(c, f_yx, p)

    # One compiled left-product serves both F*chi (p=pref) and (F*chi)*W (p=1.0).
    fchi = cuda_lhs_jit(mesh_xy, left, out_shardings=row)
    chif = cuda_lhs_jit(mesh_xy, right, out_shardings=column)

    def local_dressing(F, chiFh, FchiW, v):
        G = F + FchiW
        # Only the channel-pair matrix is reduced. The small solve sees
        # local mu RHS columns inside this manual region, never global G.
        Q = ordered_psum(G @ chiFh, ('x', 'y'))
        return _solve_dressed_rows(G, Q, v)

    dressed = jax.jit(shard_map(local_dressing, mesh=mesh_xy,
        in_specs=(row.spec, column.spec, row.spec, P()),
        out_specs=(row.spec, P()), check_vma=False), donate_argnums=(2,))
    return fchi, chif, dressed


@lru_cache(maxsize=16)
def _slice_q1_program(mesh_xy, spec):
    """Cached 1-q leading-axis slicer preserving sharding (outside ``_LR_COMPILED``)."""
    import jax
    from jax.sharding import NamedSharding

    sh = NamedSharding(mesh_xy, spec)

    def _slice_q1(arr, q_idx):
        return jax.lax.dynamic_slice_in_dim(arr, q_idx, 1, axis=0)

    return jax.jit(_slice_q1, out_shardings=sh)


@lru_cache(maxsize=16)
def _concat_q_program(mesh_xy, spec, n_q: int):
    """Cached q-axis concatenation of ``n_q`` 1-q slices (outside ``_LR_COMPILED``)."""
    del n_q
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding

    sh = NamedSharding(mesh_xy, spec)

    def _concat_q(xs):
        return jnp.concatenate(xs, axis=0)

    return jax.jit(_concat_q, out_shardings=sh)


def _run_lr_program(name, program, *operands, admit: bool = True,
                    room_bytes: int | None = None, stage_plan=None):
    """Admit and run the cached skinny-row executable; all large fields stay on device."""
    from common.collectives import warm_mesh_cliques
    from common.gpu_utils import device_budget_bytes
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    from lxkit import memory
    device_budget_bytes()
    mesh_xy = getattr(getattr(operands[0], 'sharding', None), 'mesh', None)
    if mesh_xy is not None:
        warm_mesh_cliques(mesh_xy)
    key = (program, tuple(
        (tuple(x.shape), str(x.dtype), getattr(x, 'sharding', None))
        if hasattr(x, 'shape') else type(x)
        for x in operands))
    executable = _LR_COMPILED.get(key)
    if executable is None:
        executable = program.lower(*operands).compile()
        if len(_LR_COMPILED) >= _LR_COMPILED_MAX:
            _LR_COMPILED.pop(next(iter(_LR_COMPILED)))
        _LR_COMPILED[key] = executable
    if admit:
        needed = -agreed_chunk(-compiled_new_bytes(executable))
        ranks = int(operands[0].sharding.mesh.size)
        _admit_room = (
            int(stage_plan.entry_room_bytes)
            if stage_plan is not None
            else (int(room_bytes) if room_bytes is not None else memory.room(bucketed=False))
        )
        memory.admit(name, (('distributed long-range rows', memory.priced(
            0, 'compiled long-range row program', spread=needed*ranks, ranks=ranks)),),
            _admit_room)
    return executable(*operands)


def begin(chi0_q, *, config, meta, sym, centroid_indices, wedge, mesh_xy,
          tensors_filename: str | None = None, wfn=None,
          room_bytes: int | None = None, stage_plan=None):
    """Read the channel rows and take Fχ, χFᴴ 1-q at a time before the Dyson solve.

    Returns the hand-off for :func:`finish`, or ``None`` when this run has no
    long-range channels (sys_dim not 2/3, no bare channels or ζ file, an
    unreduced q list that is not the file's).  χ₀ (n_q, μ, μ) may be either a
    device ``jax.Array`` at ``P(None,'x','y')`` or a
    :class:`common.collectives.HostSpill` /
    :class:`common.collectives.QHostSpill` in the packed centroid order.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import (
        device_put_process_local_cached, is_host_spill, slice_host_spill,
    )
    from file_io.isdf_header import off_box_lattice
    from file_io.paths import resolve_interactions_path, resolve_zeta_path
    from .restart_q_storage import deposit_bare_lr_channels, peek_bare_lr_channels
    from .v_q_g_flat import _resolve_ibz_q_list

    sys_dim = int(getattr(meta, "sys_dim", 0) or 0)
    if sys_dim not in (2, 3):
        return None
    tmp_dir = os.path.join(getattr(config, "input_dir", "") or ".", "tmp")
    n_rmu_meta = getattr(meta, "n_rmu", None)
    zeta_path = resolve_zeta_path(tmp_dir, mu_l=0, for_write=False)
    bare = peek_bare_lr_channels()
    if bare is None and (tensors_filename is not None or bool(getattr(config, "restart", False))):
        cand_restart = tensors_filename
        if not cand_restart:
            cand_restart = resolve_interactions_path(
                tmp_dir,
                n_rmu=(int(n_rmu_meta) if n_rmu_meta is not None else None),
                for_write=False,
            )
        if cand_restart:
            from file_io.restart_bundle import read_bare_lr_channels
            bare = read_bare_lr_channels(cand_restart, mesh=mesh_xy)
            if bare is not None:
                deposit_bare_lr_channels(bare)
    from file_io.commit_state import agreed_path_exists
    has_zeta_file = agreed_path_exists(zeta_path, is_file=True, mesh=mesh_xy)
    if bare is None and not has_zeta_file:
        if bool(getattr(config, "write_restart_tensors", True)):
            from common.log import message as _log_msg
            log.warning(
                f"W0_lr long-range channels skipped (sys_dim={sys_dim}): neither W0_lr_bare "
                f"in the restart bundle nor {os.path.basename(zeta_path)} is present",
                extra=_log_msg(
                    "w0_lr_skipped_no_bare_channels",
                    found=("bare LR channels", "absent (no W0_lr_bare in restart bundle and no tmp/zeta.h5)"),
                    needs="W0_lr_bare in tmp/interactions.h5 or tmp/zeta.h5 to build W0_lr for fine-grid BSE (srlr) and downfold",
                    fix="re-run `lorrax gw` in the GW directory (Stage 1 persists W0_lr_bare in tmp/interactions.h5 by default even with write_zeta = false), "
                        "keep tmp/zeta.h5, or backfill via gw.downfold_run.reconstruct_w0_lr_sidecar",
                ),
            )
        return None
    if wedge is not None:
        q_frac = np.asarray(wedge[0]["q_irr_frac"], dtype=np.float64)
    else:
        _, q_frac, *_rest, reduced = _resolve_ibz_q_list(
            sym=sym, centroid_indices=centroid_indices, kgrid=tuple(meta.kgrid),
            lattice=meta.mu_basis.lattice, context="W long-range channels")
        if reduced:
            if bool(getattr(config, "write_restart_tensors", True)):
                from common.log import message as _log_msg
                log.warning(
                    f"W0_lr long-range channels skipped (sys_dim={sys_dim}): "
                    "screening solve ran without a q-wedge bundle while IBZ q-reduction is active",
                    extra=_log_msg(
                        "w0_lr_skipped_reduced_without_wedge",
                        found=("wedge", "None while IBZ q-reduction is active"),
                        needs="explicit q-wedge bundle from screening to pair W0_lr rows with stored W0_qmunu",
                        fix="run static screening with wedge capture enabled or reconstruct W0_lr via gw.downfold_run.reconstruct_w0_lr_sidecar",
                    ),
                )
            return None
        q_frac = np.asarray(q_frac, dtype=np.float64)
    mc_avg = bool(getattr(config.head, "mc_average_vcoul_body", False))
    _bvec_exp = getattr(meta, "bvec", None)
    _vol_exp = getattr(meta, "cell_volume", None)
    if (_bvec_exp is None or _vol_exp is None) and wfn is not None:
        try:
            from ffi import _services
            _services.ensure_on_path()
            from vcoul import CoulombGeometry
            _cg = CoulombGeometry.from_wfn(wfn)
            if _bvec_exp is None:
                _bvec_exp = _cg.bvec
            if _vol_exp is None:
                _vol_exp = _cg.cell_volume
        except (AttributeError, ImportError, TypeError, ValueError) as exc:
            log.debug("lr_channels: CoulombGeometry.from_wfn fallback unavailable: %s", exc)
    _nz_exp = (
        slab_shells(np.asarray(_bvec_exp, dtype=np.float64))
        if (sys_dim == 2 and _bvec_exp is not None)
        else (0 if sys_dim == 3 else None)
    )
    _cent_md5_exp = None
    if centroid_indices is not None and getattr(meta, "mu_basis", None) is not None and getattr(meta, "fft_grid", None) is not None:
        from file_io.wfn_basis import centroid_table_md5 as _lr_cent_md5
        _cent_md5_exp = _lr_cent_md5(centroid_indices, meta.mu_basis.lattice, meta.fft_grid)
    _zcut_exp = getattr(getattr(config, "head", None), "zeta_cutoff", None)
    if _zcut_exp is None and wfn is not None and getattr(wfn, "ecutwfc", None) is not None:
        _zcut_exp = float(wfn.ecutwfc)
    _wfn_id_exp = getattr(meta, "wfn_id", None)
    if not _wfn_id_exp and wfn is not None:
        try:
            from common.parallel_transport import wfn_fingerprint as _lr_wfn_fp
            _wfn_id_exp = str(_lr_wfn_fp(wfn))
        except Exception:
            _wfn_id_exp = None
    _use_bare = _bare_lr_matches(
        bare, q_frac=q_frac, sys_dim=sys_dim, mesh_xy=mesh_xy,
        n_rmu_expected=n_rmu_meta,
        bvec_expected=_bvec_exp,
        cell_volume_expected=_vol_exp,
        centroid_md5_expected=_cent_md5_exp,
        n_z_expected=_nz_exp,
        zeta_cutoff_expected=_zcut_exp,
        wfn_id_expected=_wfn_id_exp,
    )
    if not _use_bare and not has_zeta_file:
        if bool(getattr(config, "write_restart_tensors", True)):
            from common.log import message as _log_msg
            log.warning(
                f"W0_lr long-range channels skipped (sys_dim={sys_dim}): captured W0_lr_bare "
                f"did not match the solve's q-grid/centroid basis and {os.path.basename(zeta_path)} is absent",
                extra=_log_msg(
                    "w0_lr_skipped_bare_mismatch",
                    found=("bare LR channels", "geometry mismatch with static screening solve"),
                    needs="W0_lr_bare matching this solve's q-wedge and n_rmu, or tmp/zeta.h5",
                    fix="re-run Stage 1 with matching symmetry/centroids or backfill via gw.downfold_run.reconstruct_w0_lr_sidecar",
                ),
            )
        return None
    from common.stage_plan import plan_stage_memory
    if stage_plan is not None:
        _lr_plan = stage_plan
    elif room_bytes is not None:
        _lr_plan = plan_stage_memory(
            "lr_channels.begin", mesh_xy=mesh_xy, entry_room_override=int(room_bytes),
        )
    else:
        _lr_plan = plan_stage_memory("lr_channels.begin", mesh_xy=mesh_xy)
    _lr_room = int(_lr_plan.entry_room_bytes)
    if _use_bare:
        F, ch, n_z, head_kernel, n_rmu = restore_channel_rows_from_bare(
            bare, q_frac, sys_dim=sys_dim, kgrid=meta.kgrid,
            mc_average_vcoul_body=mc_avg, mesh_xy=mesh_xy,
            stage_plan=_lr_plan,
        )
    else:
        F, ch, n_z, head_kernel, n_rmu = read_channel_rows(
            zeta_path, q_frac, sys_dim=sys_dim, kgrid=meta.kgrid,
            mc_average_vcoul_body=mc_avg,
            mesh_xy=mesh_xy,
            centroid_lattice=(None if centroid_indices is None else
                              off_box_lattice(meta.mu_basis.lattice, meta.fft_grid)),
            stage_plan=_lr_plan,
        )
    _scr_cut_cfg = getattr(getattr(config, "head", None), "screened_coulomb_cutoff", None)
    if _scr_cut_cfg is not None:
        _bvec_chk = _bvec_exp
        if _bvec_chk is None and bare is not None and bare.get("bvec") is not None:
            _bvec_chk = bare["bvec"]
        if _bvec_chk is not None:
            validate_scr_cutoff_above_lr_channels(q_frac, ch.gvec, _bvec_chk, float(_scr_cut_cfg))
    basis = getattr(meta, "mu_basis", None)
    F_run = basis.pack_axis(F, 2) if basis is not None else F
    n_q = int(chi0_q.shape[0])
    if int(F_run.shape[0]) != n_q:
        raise ValueError(
            f"lr_channels: channel rows carry {F_run.shape[0]} q rows, chi0 {n_q}")
    if int(F_run.shape[-1]) != int(chi0_q.shape[-1]):
        raise ValueError(
            f"lr_channels: channel rows carry {F_run.shape[-1]} centroids, chi0 "
            f"{chi0_q.shape[-1]}")
    fchi, chif, _ = _lr_programs(mesh_xy)
    # The physical χ is the solve's prefactor times the stored χ₀:
    # W = (1 − pref·Vχ₀)⁻¹V (gw.w_isdf.solve_w).
    from .w_isdf import _w_solve_pref_scalar
    pref = np.float64(_w_solve_pref_scalar(meta))
    chi_is_spill = is_host_spill(chi0_q)
    row_spec = P(None, None, ("x", "y"))
    col_spec = P(None, ("x", "y"), None)
    face_spec = P(None, "x", "y")
    rep0 = NamedSharding(mesh_xy, P())
    slice_row = _slice_q1_program(mesh_xy, row_spec) if n_q > 1 else None
    slice_face = (
        _slice_q1_program(mesh_xy, face_spec)
        if (not chi_is_spill and n_q > 1) else None
    )
    from common import timing
    from common.progress import LoopProgress
    owns_f_q = n_q > 1
    owns_chi_q = chi_is_spill or (n_q > 1)
    prog = None
    if (n_q > 1 or chi_is_spill) and n_q >= 1:
        prog = LoopProgress(
            n_q, title="long-range W0 channels (F*chi0)",
            item_name="q-point", max_updates=min(n_q, 10), quiet_single=True,
        )
        prog.start()
    fchi_slices = []
    chif_slices = []
    try:
        if chi_is_spill and n_q > 0 and hasattr(chi0_q, "prefetch"):
            chi0_q.prefetch(0)
        for q in range(n_q):
            F_q = None
            chi_q = None
            try:
                with timing.section("lr_channels.1q_h2d"):
                    q_dev = device_put_process_local_cached(np.int32(q), rep0) if n_q > 1 else None
                    F_q = slice_row(F_run, q_dev) if owns_f_q else F_run
                    if chi_is_spill:
                        chi_q = slice_host_spill(chi0_q, q, q + 1)
                        if q + 1 < n_q and hasattr(chi0_q, "prefetch"):
                            chi0_q.prefetch(q + 1)
                    elif n_q > 1:
                        chi_q = slice_face(chi0_q, q_dev)
                    else:
                        chi_q = chi0_q
                with timing.section("lr_channels.1q_contract"):
                    fchi_q = _run_lr_program(
                        "LR F chi", fchi, F_q, chi_q, pref,
                        admit=(q == 0), room_bytes=_lr_room,
                    )
                    chif_q = _run_lr_program(
                        "LR chi Fh", chif, chi_q, F_q, pref,
                        admit=(q == 0), room_bytes=_lr_room,
                    )
                    jax.block_until_ready((fchi_q, chif_q))
                fchi_slices.append(fchi_q)
                chif_slices.append(chif_q)
            finally:
                if owns_chi_q and isinstance(chi_q, jax.Array) and not chi_q.is_deleted():
                    chi_q.delete()
                if owns_f_q and isinstance(F_q, jax.Array) and not F_q.is_deleted():
                    F_q.delete()
            if prog is not None:
                prog.step()
        if chi_is_spill and hasattr(chi0_q, "check_errors"):
            chi0_q.check_errors(agree=True, stage="lr_channels.fchi")
        if prog is not None:
            prog.finish()
        if n_q == 1:
            Fchi = fchi_slices[0]
            chiFh = chif_slices[0]
        else:
            Fchi = _concat_q_program(mesh_xy, row_spec, n_q)(tuple(fchi_slices))
            chiFh = _concat_q_program(mesh_xy, col_spec, n_q)(tuple(chif_slices))
            jax.block_until_ready((Fchi, chiFh))
            for sl in fchi_slices:
                if isinstance(sl, jax.Array) and not sl.is_deleted():
                    sl.delete()
            for sl in chif_slices:
                if isinstance(sl, jax.Array) and not sl.is_deleted():
                    sl.delete()
    except BaseException:
        for sl in fchi_slices:
            if isinstance(sl, jax.Array) and not sl.is_deleted():
                sl.delete()
        for sl in chif_slices:
            if isinstance(sl, jax.Array) and not sl.is_deleted():
                sl.delete()
        raise
    return dict(F_run=F_run, Fchi=Fchi, chiFh=chiFh, ch=ch, n_z=n_z,
                head_kernel=head_kernel,
                q_frac=q_frac, n_rmu=n_rmu, sys_dim=sys_dim, basis=basis,
                mesh_xy=mesh_xy, room_bytes=_lr_room, stage_plan=_lr_plan)


def fchiw_slice(state, q: int, W_q_slice, *, admit: bool = True,
                room_bytes: int | None = None, stage_plan=None):
    """Compute one ``q`` row of ``(F χ) W`` from a 1-q ``W_q_slice`` ``(1, mu, mu)``."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local_cached

    mesh_xy = state["mesh_xy"]
    fchi, _, _ = _lr_programs(mesh_xy)
    q_i = int(q)
    Fchi_all = state["Fchi"]
    n_q = int(Fchi_all.shape[0])
    row_spec = P(None, None, ("x", "y"))
    owns_fchi_q = n_q > 1
    if owns_fchi_q:
        q_dev = device_put_process_local_cached(
            np.int32(q_i), NamedSharding(mesh_xy, P())
        )
        Fchi_q = _slice_q1_program(mesh_xy, row_spec)(Fchi_all, q_dev)
    else:
        Fchi_q = Fchi_all
    _sl_room = (
        int(stage_plan.entry_room_bytes)
        if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else state.get("room_bytes"))
    )
    try:
        return _run_lr_program(
            "LR F chi W (1-q)", fchi, Fchi_q, W_q_slice, np.float64(1.0),
            admit=admit, room_bytes=_sl_room,
        )
    finally:
        if owns_fchi_q and isinstance(Fchi_q, jax.Array) and not Fchi_q.is_deleted():
            Fchi_q.delete()


def finish_from_fchiw(state, FchiW, *, room_bytes: int | None = None, stage_plan=None):
    """Finish Woodbury dressing and deposit ``W0_lr`` from pre-contracted ``FchiW`` ``(Q, n_L, mu)``.

    Used by both :func:`finish` (single source of truth) and Tier-2 1-q
    host-staged Dyson so ``W(0)`` never needs to be re-materialized across all
    ``Q`` on GPU to compute ``(Ft, P)``.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh_xy = state["mesh_xy"]
    _, _, dressed = _lr_programs(mesh_xy)
    if isinstance(FchiW, (list, tuple)):
        if len(FchiW) == 1:
            FchiW = FchiW[0]
        else:
            row_spec = P(None, None, ("x", "y"))
            FchiW = _concat_q_program(mesh_xy, row_spec, len(FchiW))(tuple(FchiW))
    from common.collectives import device_put_process_local
    v = device_put_process_local(state['ch'].v, NamedSharding(mesh_xy, P()))
    _fin_room = (
        int(stage_plan.entry_room_bytes)
        if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else state.get("room_bytes"))
    )
    Ft, P_device = _run_lr_program(
        "LR Woodbury dressing", dressed,
        state['F_run'], state['chiFh'], FchiW, v,
        room_bytes=_fin_room,
    )
    # P is small channel-pair metadata and deliberately replicated. Only its
    # local replica leaves the device; no centroid row field is transferred.
    Pm = np.asarray(P_device.addressable_data(0))
    # P = F χ_b Fᴴ, χ_b = (1 − χV_b)⁻¹χ the response to the positive V_b, is
    # negative definite for the NSD static χ₀ (MoS₂ 9×9: max λ_max/|λ_min| =
    # −9·10⁻⁵).  Γ is excluded: there the G = 0 channel's P vanishes by
    # orthogonality, sign undetermined.  A χ without the Dyson prefactor gave
    # +4·10³, a bare-v split of a mini-BZ-averaged V +1.  The GW run goes on;
    # only W0_lr is withheld, so an srlr BSE refuses on this restart by name.
    lam = np.linalg.eigvalsh(Pm)
    off = np.linalg.norm(state["q_frac"], axis=1) > 1e-12
    ratio = lam[:, -1] / np.maximum(np.abs(lam[:, 0]), 1e-300)
    worst = float(np.max(ratio[off])) if off.any() else float("nan")
    if worst > 1e-3:
        import warnings
        warnings.warn(
            f"GATE lr_channels_negative_P: got max λ_max/|λ_min| = {worst:.3e} "
            "for W0's dressed channel polarizability P at q != 0; want <= 1e-3 "
            "(P <= 0); why: χ₀, V and W disagree (prefactor, kernel or q "
            "rows), so F~ and P would not split this W0.  W0_lr is not "
            "written; a kgrid_fine BSE (srlr W interpolation) will refuse on "
            "this restart.",
            RuntimeWarning, stacklevel=2)
        return
    basis = state["basis"]
    if basis is not None and not basis.is_identity:
        Ft = basis.unpack_axis(Ft, 2)
    from .restart_q_storage import deposit_lr_channels
    deposit_lr_channels(dict(
        Ft=Ft, n_rmu_logical=int(state["n_rmu"]), mesh=mesh_xy,
        P=Pm, gvec=state["ch"].gvec,
        v=state["ch"].v, q_frac=state["q_frac"], n_z=int(state["n_z"]),
        sys_dim=int(state["sys_dim"]), head_kernel=state["head_kernel"]))
    log.debug(f"  W long-range channels: {Pm.shape[-1]} per q on {Pm.shape[0]} q "
          f"(sys_dim {state['sys_dim']}, |G_z| <= {state['n_z']}); P definiteness "
          f"max λ_max/|λ_min| {worst:.3e}; dressed form factors F~ and P "
          f"deposited for the restart")


def finish(state, W_q, *, room_bytes: int | None = None, stage_plan=None):
    """(F χ) W 1-q at a time, the Woodbury dressing, and the deposit for the restart writer."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import (
        device_put_process_local_cached, is_host_spill, slice_host_spill,
    )

    mesh_xy = state["mesh_xy"]
    n_q = int(W_q.shape[0])
    w_is_spill = is_host_spill(W_q)
    owns_w_q = w_is_spill or (n_q > 1)
    face_spec = P(None, "x", "y")
    rep0 = NamedSharding(mesh_xy, P())
    slice_face = (
        _slice_q1_program(mesh_xy, face_spec)
        if (not w_is_spill and n_q > 1) else None
    )
    _fin_room = (
        int(stage_plan.entry_room_bytes)
        if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else state.get("room_bytes"))
    )
    if _fin_room is None and n_q > 0:
        from common.stage_plan import plan_stage_memory
        _fin_room = int(
            plan_stage_memory("lr_channels.finish", mesh_xy=mesh_xy).entry_room_bytes
        )
    from common import timing
    from common.progress import LoopProgress
    prog = None
    if (n_q > 1 or w_is_spill) and n_q >= 1:
        prog = LoopProgress(
            n_q, title="long-range W0 channels (F*chi0*W)",
            item_name="q-point", max_updates=min(n_q, 10), quiet_single=True,
        )
        prog.start()
    fchiw_slices = []
    try:
        if w_is_spill and n_q > 0 and hasattr(W_q, "prefetch"):
            W_q.prefetch(0)
        for q in range(n_q):
            W_q_1 = None
            try:
                with timing.section("lr_channels.1q_h2d"):
                    if w_is_spill:
                        W_q_1 = slice_host_spill(W_q, q, q + 1)
                        if q + 1 < n_q and hasattr(W_q, "prefetch"):
                            W_q.prefetch(q + 1)
                    elif n_q > 1:
                        q_dev = device_put_process_local_cached(np.int32(q), rep0)
                        W_q_1 = slice_face(W_q, q_dev)
                    else:
                        W_q_1 = W_q
                with timing.section("lr_channels.1q_contract"):
                    sl = fchiw_slice(state, q, W_q_1, admit=(q == 0), room_bytes=_fin_room)
                    jax.block_until_ready(sl)
                fchiw_slices.append(sl)
            finally:
                if owns_w_q and isinstance(W_q_1, jax.Array) and not W_q_1.is_deleted():
                    W_q_1.delete()
            if prog is not None:
                prog.step()
        if w_is_spill and hasattr(W_q, "check_errors"):
            W_q.check_errors(agree=True, stage="lr_channels.fchiw")
        if prog is not None:
            prog.finish()
        return finish_from_fchiw(state, fchiw_slices, room_bytes=_fin_room)
    finally:
        for sl in fchiw_slices:
            if isinstance(sl, jax.Array) and not sl.is_deleted():
                sl.delete()


# ---------------------------------------------------------------------------
# The smooth long-range model between coarse q (consumed by bse.bse_densify)
# ---------------------------------------------------------------------------
#: Window radii as fractions of the BZ inscribed radius q_ins: the model owns
#: W for |q| < r_a, hands it to the interpolant by |q| = r_b (quintic
#: smoothstep), and is fitted on 0 < |q| < r_b.  r_b < q_ins keeps every
#: windowed q on one WS slot.  MoS₂ 9×9 (q_ins 0.607 bohr⁻¹): 0.20 → 0.55.
WINDOW_INNER = 1.0 / 3.0
WINDOW_OUTER = 0.9
#: Highest polynomial degree of the F̃ fit; lowered until the monomial count
#: is at most half the fitted q (a determined least-squares problem).
MAX_DEG_F = 4
#: Highest order in |q|² of the P fit: the head runs to |q|^{2(MAX_DEG_P+1)},
#: the other elements to |q|^{2 MAX_DEG_P}.
MAX_DEG_P = 3
#: Highest total degree of the direction-resolved P terms (every monomial of
#: the components of q); above it, up to the order of MAX_DEG_P, the terms
#: are radial, |q|^{2k}.
MAX_DEG_P_DIR = MAX_DEG_F


def window(qn, r_a, r_b):
    """w(|q|): 1 below r_a, quintic smoothstep 1 → 0 on [r_a, r_b], 0 above."""
    x = np.clip((np.asarray(qn, dtype=np.float64) - r_a) / (r_b - r_a), 0.0, 1.0)
    return 1.0 - x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)


def _monomials(q, deg, scale):
    """All monomials of total degree ≤ deg in the periodic components of q/scale."""
    from itertools import combinations_with_replacement
    x = np.asarray(q, dtype=np.float64) / scale
    cols = [np.ones(len(x))]
    for d in range(1, deg + 1):
        for c in combinations_with_replacement(range(x.shape[1]), d):
            cols.append(np.prod(x[:, list(c)], axis=1))
    return np.stack(cols, axis=1)


def _p_terms(dim, degrees, d_dir):
    """The columns of one class of P elements: every monomial (a tuple of
    component indices) of total degree d ≤ d_dir, and the radial |x|^d (an
    int) for the even d above it."""
    from itertools import combinations_with_replacement
    terms = []
    for d in degrees:
        if d <= d_dir:
            terms += list(combinations_with_replacement(range(dim), d))
        elif d % 2 == 0:
            terms.append(int(d))
    return terms


def _p_design(x, terms):
    """(n, len(terms)) values of :func:`_p_terms`' columns at x = q/r_fit."""
    r2 = np.sum(x * x, axis=1)
    return np.stack([r2 ** (t // 2) if isinstance(t, int)
                     else np.prod(x[:, list(t)], axis=1) for t in terms], axis=1)


def _full_column_rank(A, rtol=1e-8):
    """True when A's columns, normalized, are independent to ``rtol``."""
    if A.shape[1] > A.shape[0]:
        return False
    An = A / np.maximum(np.linalg.norm(A, axis=0), 1e-300)
    s = np.linalg.svd(An, compute_uv=False)
    return bool(s[-1] > rtol * s[0])


def fit_model(qc, Ft, P, *, r_mu, S_cart, c0, sys_dim, r_fit):
    """Fit the smooth long-range model on the coarse q with 0 < |q| < r_fit.

    * F̃_aμ(q) e^{+iq·r_μ} — complex polynomial in Cartesian q (in-plane for a
      slab), one per (a, μ); the Bloch phase of the home-cell centroid is
      removed first so what is fitted is smooth.
    * P(q) with its q-direction dependence, in the periodic components of q
      (x = q/r_fit).  Three classes of elements, each a least-squares
      polynomial with every monomial up to a direction-resolved degree and
      radial |q|^{2k} terms above it, up to the order of MAX_DEG_P:

      - head P_00 (the literal-G = 0 channel c0): even degrees 2 … 2(degP+1),
        fitted as P_00/|q|² so the degree-2 part is q·S·q with S a full
        tensor, softly anchored to the head tensor S_cart (the restart's
        S_cart_head, S_eff(0) under head_correction = full) by one row per
        component, weighted so the penalty is ‖S_fit − Re S‖²_F / dim (for an
        isotropic deviation, the single row y_00(0) = S̄ of the radial fit
        this replaced).  Soft, because the ISDF-projected P_00/q² need not
        tend to S exactly (MoS₂ 9×9 radial fit: hard anchor −0.2434, soft
        −0.2368, 12×12 truth −0.2393 at |q| = 0.101 bohr⁻¹).
      - wings P_0a, P_a0 (a slab's G_z ≠ 0 against G_z = 0): degrees 1 … 2(degP+1),
        no constant (charge neutrality).
      - the G_z ≠ 0 block P_ab: degrees 0 … 2·degP.

      The direction-resolved degree of each class is lowered from
      MAX_DEG_P_DIR until the class has at most half as many columns as
      fitted q and its columns are independent on the coarse points; at the
      floor (head 2, others 0) the fit is the radial one in |q|², with the
      head's leading term still q·S·q.  degP is at most one less than the
      number of distinct |q|.

    qc (n_q, 3) Cartesian WS-representative q, bohr⁻¹; Ft (n_q, n_L, N);
    P (n_q, n_L, n_L); r_mu (N, 3) Cartesian centroids, bohr; S_cart (3, 3);
    c0 the G = 0 channel index.  Returns the model (a dict of coefficients)
    and the fit residuals.
    """
    dim = 2 if int(sys_dim) == 2 else 3
    qn = np.linalg.norm(qc, axis=1)
    sel = np.flatnonzero((qn > 1e-9) & (qn < r_fit))
    if sel.size < 2:
        raise ValueError(
            f"GATE srlr_fit_points: {sel.size} coarse q inside the fit radius "
            f"{r_fit:.3f} bohr^-1; want >= 2; why: no long-range model can be "
            "fitted; fix: a denser coarse GW grid.")
    deg = MAX_DEG_F
    while deg > 0 and _monomials(qc[:1, :dim], deg, 1.0).shape[1] > sel.size // 2:
        deg -= 1
    A = _monomials(qc[sel, :dim], deg, r_fit)
    ph = np.exp(1j * (qc[sel] @ r_mu.T))                       # (n_fit, N)
    Y = (Ft[sel] * ph[:, None, :]).reshape(sel.size, -1)
    cF = np.linalg.lstsq(A, Y, rcond=None)[0]
    res_F = np.linalg.norm(A @ cF - Y) / max(np.linalg.norm(Y), 1e-300)

    n_L = P.shape[-1]
    shells = np.unique(np.round(qn[sel], 6)).size
    degP = max(0, min(MAX_DEG_P, shells - 1))
    x = qc[sel, :dim] / r_fit
    x2 = np.sum(x * x, axis=1)
    Pf = P[sel].reshape(sel.size, -1)
    budget = sel.size // 2
    cls_idx = np.full((n_L, n_L), 2)               # 0 head, 1 wings, 2 G_z block
    cls_idx[c0, :] = cls_idx[:, c0] = 1
    cls_idx[c0, c0] = 0
    S_re = np.real(np.asarray(S_cart))[:dim, :dim]
    S_re = 0.5 * (S_re + S_re.T)

    def head_anchor(terms):
        # q·S·q: the coefficient of x_i x_j/|x|² is S_ii, or 2 S_ij for i < j;
        # weights make the penalty ‖S_fit − S‖²_F / dim.
        rows, rhs = [], []
        for k, t in enumerate(terms):
            if isinstance(t, tuple) and len(t) == 2:
                i, j = t
                w = 1.0 / np.sqrt(dim if i == j else 2 * dim)
                rows.append(w * np.eye(1, len(terms), k)[0])
                rhs.append(w * (S_re[i, i] if i == j else 2.0 * S_re[i, j]))
        return np.asarray(rows), np.asarray(rhs)

    classes = []
    for kind, degrees, d_min, step in ((0, range(2, 2 * degP + 3, 2), 2, 2),
                                       (1, range(1, 2 * degP + 3), 0, 1),
                                       (2, range(0, 2 * degP + 1), 0, 1)):
        cols = np.flatnonzero(cls_idx.ravel() == kind)
        if cols.size == 0:
            continue
        top = max(d_min, min(MAX_DEG_P_DIR, max(degrees)))
        for d_dir in range(top - (top - d_min) % step, d_min - 1, -step):
            terms = _p_terms(dim, degrees, d_dir)
            A = _p_design(x, terms)
            b = Pf[:, cols]
            if kind == 0:               # P_00/|q|² against x^α/|x|²
                A, b = A / x2[:, None], b / (x2 * r_fit ** 2)[:, None]
                ra, rb = head_anchor(terms)
                A, b = np.vstack([A, ra]), np.vstack([b, rb[:, None]])
            if d_dir == d_min or (len(terms) <= budget and _full_column_rank(A)):
                break
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        classes.append(dict(cols=cols, terms=terms, coef=coef, head=kind == 0,
                            d_dir=int(d_dir)))
    model = dict(cF=cF, deg=deg, P_classes=classes, degP=degP, c0=int(c0),
                 r_fit=float(r_fit), r_mu=r_mu, dim=dim, n_L=n_L, N=Ft.shape[-1])
    Pm = model_P(model, qc[sel])
    res_P = np.linalg.norm(Pm - P[sel]) / np.linalg.norm(P[sel])
    S_fit = model_head_tensor(model)
    eigs = np.linalg.eigvalsh(S_fit)
    lam = float(np.max(eigs))
    if lam > 1e-3 * float(np.max(np.abs(eigs))):
        # P <= 0 makes S <= 0.  A positive direction means P_00/q² near Γ is
        # not q·S·q + a polynomial on these coarse q (a metal, where P_00 → const,
        # or too few q), so the model's W^LR near Γ is an extrapolation.
        import warnings
        warnings.warn(
            f"GATE srlr_head_fit_sign: got the fitted head tensor's largest "
            f"eigenvalue {lam:+.4f} > 0 (anchor S diagonal "
            f"{np.round(np.diag(S_re), 4).tolist()}); want S_fit <= 0 as P <= 0; "
            "why: the coarse P_00/q^2 is not q.S.q plus a polynomial near Gamma; "
            "fix: a denser coarse GW grid.", RuntimeWarning, stacklevel=2)
    return model, dict(n_fit=int(sel.size), deg_F=deg, deg_P=degP,
                       deg_P_dir=tuple(c["d_dir"] for c in classes),
                       S_fit=S_fit, relres_F=float(res_F), relres_P=float(res_P))


def model_head_tensor(model):
    """The fitted head's q² tensor S_fit (dim × dim): P_00 → q·S_fit·q as q → 0."""
    dim = model["dim"]
    S = np.zeros((dim, dim))
    for c in model["P_classes"]:
        if not c["head"]:
            continue
        for k, t in enumerate(c["terms"]):
            if isinstance(t, tuple) and len(t) == 2:
                i, j = t
                val = float(np.real(c["coef"][k, 0]))
                if i == j:
                    S[i, i] = val
                else:
                    S[i, j] = S[j, i] = 0.5 * val
    return S


def model_P(model, qc):
    """P_m(q) (n, n_L, n_L) from :func:`fit_model`'s coefficients."""
    qc = np.asarray(qc, dtype=np.float64)
    x = qc[:, :model["dim"]] / model["r_fit"]
    n_L = model["n_L"]
    Pm = np.zeros((len(qc), n_L * n_L), np.complex128)
    for c in model["P_classes"]:
        val = _p_design(x, c["terms"]) @ c["coef"]
        if c["head"]:                   # |q|² Σ c x^α/|x|² = r_fit² Σ c x^α
            val = val * model["r_fit"] ** 2
        Pm[:, c["cols"]] = val
    Pm = Pm.reshape(-1, n_L, n_L)
    return 0.5 * (Pm + np.conj(np.swapaxes(Pm, -1, -2)))


def model_rows(model, qc):
    """F̃_m(q) (n, n_L, N) from :func:`fit_model`'s coefficients."""
    qc = np.asarray(qc, dtype=np.float64)
    A = _monomials(qc[:, :model["dim"]], model["deg"], model["r_fit"])
    F = (A @ model["cF"]).reshape(len(qc), model["n_L"], model["N"])
    return F * np.exp(-1j * (qc @ model["r_mu"].T))[:, None, :]


def screened_lr(P, v):
    """D = [diag(1/v) − P]⁻¹ = (1 − diag(v) P)⁻¹ diag(v), (n, n_L, n_L); v = 0 allowed."""
    n = P.shape[-1]
    return np.linalg.solve(np.eye(n)[None] - v[:, :, None] * P,
                           v[:, :, None] * np.eye(n)[None])
