"""Bispinor V_q^{μ_L, ν_L} orchestrator — thin loop over the unified tile kernel.

Conventions (``common.gamma_matrices``): the stored matrices are
γ̃^μ ≡ γ^0 γ^μ, so γ̃^0 = I_4 and γ̃^i = α^i on 4-spinors, and every
channel density is written with ψ† (never ψ̄):

    ρ^{μ_L}(r) = ψ† γ̃^{μ_L} ψ ≈ Σ_a ζ_{μ_L,a}(r) ρ^{μ_L}(r_a)

The μ_L = 0 channel is the charge density; the μ_L ∈ {1,2,3} channels
are CURRENT densities ψ† α^i ψ (not spin densities — α^i couples the
large and small bispinor components).  We work in Coulomb gauge, where
the photon propagator couples the four channels by

    V^{μ_L,ν_L}_q(μ,ν) = Σ_K  ζ̄_{μ_L,μ}(K) · d^{μ_L,ν_L}(K) · v(K) · ζ_{ν_L,ν}(K)
    d^{0,0}      = 1
    d^{i,j}      = −(δ_ij − K̂_i K̂_j)       (spatial metric × projector)
    d^{0,i}=d^{i,0} = 0                    (Coulomb-gauge cross term)

so out of the 16 (μ_L, ν_L) blocks:
    6 zero by gauge — never computed.
    1 charge-charge (CC) — (0, 0).
    9 transverse-transverse (TT) — (i, j) for i, j ∈ {1, 2, 3}, of which
        3 diagonal (Hermitian on the centroid axes by themselves) and
        6 off-diagonal (3 unique pairs related by Hermitian transpose).

This module handles the **7 unique kernel calls** (CC + 3 TT diagonal +
3 TT off-diagonal upper).  Each tile is computed by exactly the same
``gw.v_q_g_flat._compute_V_q_g_flat_one_tile`` primitive that drives the scalar
charge-only V_q.  After each tile, the result streams to a per-tile
HDF5 dataset and the device array is freed.  Peak GPU memory equals
that of one scalar V_q tile — never the full bispinor object.

Hermitian-redundant tiles ((j, i) for i < j ∈ {1,2,3}) are NOT
materialised on disk.  The reader (:class:`BispinorVqReader`) returns
them on demand by transposing + conjugating the companion tile.

Public surface
--------------
* :func:`compute_V_q_bispinor_g_flat_to_h5` — the orchestrator.
* :class:`BispinorVqReader` — open the output file and fetch any
  (μ_L, ν_L) tile, including the gauge-zero and Hermitian-redundant
  cases, with a uniform interface.
"""

from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import barrier
from common.log import get_logger

log = get_logger(__name__)




# 7 (μ_L, ν_L) tiles for which the unified kernel runs:
UNIQUE_TILES: tuple[tuple[int, int], ...] = (
    (0, 0),                              # CC
    (1, 1), (2, 2), (3, 3),              # TT diagonal
    (1, 2), (1, 3), (2, 3),              # TT off-diagonal upper triangular
)

# 6 gauge-zero tiles: (0, i) and (i, 0) for i ∈ {1, 2, 3}
ZERO_TILES: frozenset = frozenset(
    [(0, i) for i in (1, 2, 3)] + [(i, 0) for i in (1, 2, 3)]
)

# 3 Hermitian-redundant tiles paired with their companions in UNIQUE_TILES.
# Reader retrieves V[j,i] = conj(swapaxes(V[i,j], -1, -2)) for these.
HERMITIAN_PAIRS: dict[tuple[int, int], tuple[int, int]] = {
    (2, 1): (1, 2),
    (3, 1): (1, 3),
    (3, 2): (2, 3),
}

V_QMUNU_FORMAT = "bispinor_lorentz_v2"
V_QMUNU_INVENTORY_SCHEMA = 1
V_QMUNU_INVENTORY_DATASET = "v_qmunu_unique_tile_inventory"
V_QMUNU_DATA_READY_DATASET = "v_qmunu_data_ready"
# One generation receipt per written file: the producing policy (formatted
# Coulomb policy, TT head flag) plus a fresh generation id.  The restart
# tensor written in the same run copies it; a restart refuses a file whose
# receipt differs (``file_io.restart_bundle.require_bispinor_v_pairing``).
V_QMUNU_RECEIPT_DATASET = "v_qmunu_generation_receipt"
#: The rule the tiles' q+G=0 head slots are built with.  Bump it whenever a
#: builder change moves the stored tiles under an unchanged deck, so a file
#: from before the change is refused on restart.  v1: bulk CC/TT tiles take
#: the mini-BZ head average under ``mc_average_vcoul_body`` (48634c903).
V_QMUNU_HEAD_RULE = "minibz-head-v1"
V_QMUNU_TILE_DTYPE = np.dtype(np.complex128)


def tile_dataset_name(mu_L: int, nu_L: int) -> str:
    """Stable per-tile dataset name in the output HDF5.

    Charge channel uses ``V_qmunu_CC``; transverse uses ``V_qmunu_TT_ij``.
    Reader grep-matches these names so don't rename without updating
    :class:`BispinorVqReader`.
    """
    if (mu_L, nu_L) == (0, 0):
        return "V_qmunu_CC"
    return f"V_qmunu_TT_{mu_L}{nu_L}"


def _expected_unique_tile_inventory(
    *, n_q_total: int, n_rmu_C: int, n_rmu_T: int,
) -> dict:
    """Return the one canonical receipt for a complete bispinor-V file."""
    tiles = []
    for mu_L, nu_L in UNIQUE_TILES:
        n_L = n_rmu_C if mu_L == 0 else n_rmu_T
        n_R = n_rmu_C if nu_L == 0 else n_rmu_T
        tiles.append({
            "lorentz": [mu_L, nu_L],
            "name": tile_dataset_name(mu_L, nu_L),
            "logical_shape": [n_q_total, n_L, n_R],
            "dtype": V_QMUNU_TILE_DTYPE.name,
        })
    return {"schema": V_QMUNU_INVENTORY_SCHEMA, "tiles": tiles}


def _inventory_json(*, n_q_total: int, n_rmu_C: int,
                    n_rmu_T: int) -> str:
    return json.dumps(
        _expected_unique_tile_inventory(
            n_q_total=n_q_total, n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T),
        sort_keys=True, separators=(",", ":"),
    )


def _validate_unique_tile_datasets(
    h5_file, *, filename: Path, n_q_total: int,
    n_rmu_C: int, n_rmu_T: int,
) -> None:
    """Validate every physical tile without opening a collective reader."""
    expected = _expected_unique_tile_inventory(
        n_q_total=n_q_total, n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T)
    from symmetry_maps import QIRR_TABLE_SUFFIX
    expected_names = {tile["name"] for tile in expected["tiles"]}
    actual_names = {
        name for name in h5_file.keys()
        if name.startswith("V_qmunu_") and not name.endswith(QIRR_TABLE_SUFFIX)
    }
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        unexpected = sorted(actual_names - expected_names)
        raise ValueError(
            f"{filename}: incomplete bispinor-V unique-tile set; "
            f"missing={missing}, unexpected={unexpected}.")
    for tile in expected["tiles"]:
        dataset = h5_file[tile["name"]]
        expected_shape = tuple(tile["logical_shape"])
        if tuple(dataset.shape) != expected_shape:
            raise ValueError(
                f"{filename}: tile {tile['name']} has storage shape "
                f"{tuple(dataset.shape)}, expected exact logical shape "
                f"{expected_shape}.")
        if np.dtype(dataset.dtype) != V_QMUNU_TILE_DTYPE:
            raise ValueError(
                f"{filename}: tile {tile['name']} has dtype "
                f"{np.dtype(dataset.dtype).name}, expected "
                f"{V_QMUNU_TILE_DTYPE.name}.")


def _publish_unique_tile_inventory(
    h5_file, *, filename: Path, n_q_total: int,
    n_rmu_C: int, n_rmu_T: int,
) -> None:
    """Certify a staged tile file, publishing readiness as the last write."""
    h5_file.create_dataset(
        V_QMUNU_DATA_READY_DATASET, data=np.bool_(False))
    _validate_unique_tile_datasets(
        h5_file, filename=filename, n_q_total=n_q_total,
        n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T)
    h5_file.create_dataset(
        "v_qmunu_format", data=np.bytes_(V_QMUNU_FORMAT))
    h5_file.create_dataset(
        V_QMUNU_INVENTORY_DATASET,
        data=np.bytes_(_inventory_json(
            n_q_total=n_q_total, n_rmu_C=n_rmu_C,
            n_rmu_T=n_rmu_T)))
    h5_file.attrs["unique_tiles"] = json.dumps(
        [list(t) for t in UNIQUE_TILES])
    h5_file.attrs["zero_tiles"] = json.dumps(
        [list(t) for t in sorted(ZERO_TILES)])
    h5_file.attrs["hermitian_pairs"] = json.dumps(
        [[list(k), list(v)] for k, v in HERMITIAN_PAIRS.items()])
    h5_file.flush()
    h5_file[V_QMUNU_DATA_READY_DATASET][()] = np.bool_(True)
    h5_file.flush()


def _tile_logical_shape(
    mu_L: int, nu_L: int, *, n_q_total: int,
    n_rmu_C: int, n_rmu_T: int,
) -> tuple[int, int, int]:
    n_L = n_rmu_C if mu_L == 0 else n_rmu_T
    n_R = n_rmu_C if nu_L == 0 else n_rmu_T
    return (n_q_total, n_L, n_R)


def _require_tile_carrier(
    array, *, name: str, logical_shape: tuple[int, int, int],
) -> None:
    carrier_shape = tuple(int(x) for x in array.shape)
    if (carrier_shape[0] != logical_shape[0]
            or any(got < need for got, need in
                   zip(carrier_shape[1:], logical_shape[1:]))):
        raise ValueError(
            f"{name}: carrier shape {carrier_shape} cannot supply logical "
            f"tile shape {logical_shape}.")
    if np.dtype(array.dtype) != V_QMUNU_TILE_DTYPE:
        raise ValueError(
            f"{name}: carrier dtype {np.dtype(array.dtype).name}, expected "
            f"{V_QMUNU_TILE_DTYPE.name}; refusing a silent precision cast.")


# ---------------------------------------------------------------------------
# Geometry helper: K_cart on the sphere for the transverse projector
# ---------------------------------------------------------------------------


#: ``T_ab`` by (bvec, cell volume, sys_dim, kgrid).  It is pure geometry and
#: the mini-BZ draw is seeded, so a hit is the array a recompute makes, bit
#: for bit; the bispinor bank subtracts it at every SC map (0.8 s per map on
#: Fe 4^3 before this table).  Callers get a copy.
_TT_HEAD_TENSORS: dict = {}


def _tt_head_tensor(
    *, bvec: np.ndarray, cell_volume: float, sys_dim: int, kgrid,
) -> np.ndarray:
    """``T_ab = ⟨v(q) P^T_ab(q̂)⟩_mBZ`` at q=Γ, BARE units, computed once per geometry."""
    key = (np.asarray(bvec, dtype=np.float64).tobytes(), float(cell_volume),
           int(sys_dim), tuple(int(s) for s in kgrid))
    held = _TT_HEAD_TENSORS.get(key)
    if held is None:
        held = _compute_tt_head_tensor(bvec=bvec, cell_volume=cell_volume,
                                       sys_dim=sys_dim, kgrid=kgrid)
        _TT_HEAD_TENSORS[key] = held
    return held.copy()


def _compute_tt_head_tensor(
    *, bvec: np.ndarray, cell_volume: float, sys_dim: int, kgrid,
) -> np.ndarray:
    """``T_ab = ⟨v(q) P^T_ab(q̂)⟩_mBZ`` at q=Γ, BARE units.

    The missing q=Γ, G=0 slot of the bare TT tiles — see
    ``_make_per_q_v_builder_for_tile``'s ``tt_head_correction`` docstring
    and ``docs/theory/four-current-head-corrections.md`` §2.1.  One (3,3) tensor call per
    run (not per tile, not per q); callers slice ``T[i, j]``.  Routed
    through the same ``vcoul`` mini-BZ sampler ``q0_average`` uses for the
    charge head's ``vc0`` — no second sampler.  This helper owns the
    positive geometric projector average; the returned TT propagator applies
    the Coulomb-gauge spatial-metric minus once, after the optional head-slot
    replacement, in ``_make_per_q_v_builder_for_tile``.
    """
    from ffi import _services
    _services.ensure_on_path()
    import vcoul
    if int(sys_dim) not in (2, 3):
        raise ValueError(
            f"_tt_head_tensor: tt_head_correction is only implemented for "
            f"sys_dim in (2, 3) (slab / bulk); got sys_dim={sys_dim}.  Box "
            f"truncation (sys_dim=0) never zeros its q=Γ, G=0 slot, so it "
            f"needs no head substitute (vcoul.box_0d.Box0D._v_bare_per_q's "
            f"own docstring), so no route that requests the TT head may run "
            f"at sys_dim={sys_dim}.")
    geometry = vcoul.CoulombGeometry(
        bvec=np.asarray(bvec, dtype=np.float64), cell_volume=float(cell_volume))
    kernel = vcoul.get_kernel(sys_dim)
    return np.asarray(
        kernel.q0_average_transverse_tensor(
            geometry, tuple(int(s) for s in kgrid),
            # Bulk v(q)~1/q^2 gives the pure-Sobol estimator infinite
            # variance; Bulk3D's owner requires its analytic sphere term
            # for a production head.  The slab sibling deliberately keeps
            # that 3D term off (its flag only widens the Voronoi fold).
            analytic_sphere=(int(sys_dim) == 3),
        ),
        dtype=np.float64)


#: Bounded cache of per-q v(q+G) tile builders keyed on geometry + tile indices,
#: and a tiny shared cache of the full 3x3 transverse projector evaluation per
#: (geometry, q_irr_frac, gvec_components) so the 6 TT tiles compute v(q+G) and
#: P^T(K) ONCE per batch instead of 6 times.
_TILE_BUILDER_CACHE: dict = {}
_TT_PROJECTOR_CACHE: dict = {}


def _make_per_q_v_builder_for_tile(
    *,
    mu_L: int, nu_L: int,
    bvec: np.ndarray, cell_volume: float, sys_dim: int,
    vcoul_cutoff_ry: float | None,
    bdot: np.ndarray | None = None,
    eps_K2: float = 1e-30,
    kgrid=None,
    tt_head_correction: bool = False,
    tt_head_tensor: np.ndarray | None = None,
    current_U: np.ndarray | None = None,
    v_head_fn=None,
):
    """Return ``builder(q_irr_frac, gvec_components) → (n_q, ngkmax) c128``.

    CC tile (μ_L=ν_L=0): bare Coulomb ``v(q+G)`` (real, ≥0).
    TT diagonal (i=j): ``−v(q+G) · (1 − K̂_i²)``.
    TT off-diagonal (i≠j): ``+v(q+G) · K̂_i K̂_j``.

    ``v_head_fn`` (``v_q_g_flat.v_head_fn_in_V``) is the head-slot value the
    scalar V carries at q ≠ 0: the mini-BZ average ``⟨v⟩`` at every argmin
    ``|q+G|`` slot.  The CC tile takes it as the scalar V does; a TT tile
    takes ``⟨v⟩ P^T(K̂)``, which keeps the trace (``tr P^T = 2``) of the
    tensor average ``⟨v P^T⟩`` exactly but not its anisotropy (the
    traceless part is taken at the cell's point direction ``K̂``).

    The ``K̂`` factor uses ``K2_safe = max(|q+G|², eps_K2)`` to keep
    the per-q-Γ slot finite; at K=0 the bare ``v`` is already zero
    (compute_v_q_per_G guards ``denom_zero``), so the product is zero
    regardless of t.  Head correction at q=Γ flows through the CC
    tile's ``g0_acc``; transverse tiles intentionally omit it —
    UNLESS ``tt_head_correction=True``.

    ``tt_head_correction`` (default False, byte-identical to every
    existing deck when off).  The charge structure factor obeys
    ``M_mn(q→0, G=0) → δ_mn``, an exact identity independent of direction,
    so replacing the zeroed CC slot needs only the scalar cell average
    ``⟨v⟩``.  The CURRENT structure factor ``⟨m|α^i|n⟩`` has no such
    limit — it is finite and generically non-diagonal — and the bare
    transverse propagator's projector ``P^T_ij(K̂) = δ_ij − K̂_iK̂_j`` is
    direction-dependent with NO limit as K→0 either.  A single grid point
    (the zeroed q=Γ, G=0 slot) cannot represent either fact, and the
    measured correction is not negligible: on the bi4 (MoS2 4×4) deck the
    missing rank-1 head is comparable in Frobenius norm to the WHOLE
    stored q=Γ TT slab (ratio 0.97/1.04/6.0 for the 11/22/33 tiles) and
    the eqp effect is ≈0.2 meV at 4×4, decaying only as ~1/√N_k — the same
    slow 2D decay that makes the charge head correction mandatory.

    When on, the q=Γ, G=0 slot of a TT tile is replaced by the mini-BZ
    Voronoi cell average ``−⟨v(q) P^T_ij(q̂)⟩_mBZ``
    (:func:`_tt_head_tensor`) instead of being left at zero.  This is the
    SAME mechanism the CC
    charge exchange head uses conceptually — a mini-BZ-averaged
    replacement for an otherwise-undefined q→0 grid point — expressed at
    the SAME site the value already flows through: the returned
    ``v_per_G`` table.  No second Dyson/Σ code path is added; the
    existing ``(μ,ν)`` convolution (``gw.v_q_g_flat``) and the existing
    Σ^B kernel (``gw.sigma_x_bispinor``) consume the corrected tile
    exactly as they consume any other value in it, which is what makes
    this a rank-1 update in centroid space after the ``Σ_G`` contraction
    (``ζ(q=Γ,μ,G=0)`` is the only nonzero-weight ζ row at that slot) even
    though nothing here builds ``ζ`` or an outer product explicitly.
    """
    from .compute_vcoul import compute_v_q_per_G

    is_CC = (mu_L == 0 and nu_L == 0)
    if not is_CC:
        if not (1 <= mu_L <= 3 and 1 <= nu_L <= 3):
            raise ValueError(
                f"_make_per_q_v_builder_for_tile: TT tile indices must "
                f"satisfy 1 ≤ μ_L, ν_L ≤ 3; got ({mu_L}, {nu_L}).")
        i, j = mu_L - 1, nu_L - 1
        from ffi import _services
        _services.ensure_on_path()
        from vcoul import COULOMB_GAUGE_TT_SIGN, transverse_projector
        tt_metric_sign = float(COULOMB_GAUGE_TT_SIGN)
    bvec_f = np.asarray(bvec, dtype=np.float64)
    bdot_f = None if bdot is None else np.asarray(bdot, dtype=np.float64)
    U_f = None if current_U is None else np.asarray(current_U)

    _tt_correction_value = None
    if tt_head_correction and not is_CC:
        if kgrid is None:
            raise ValueError(
                "_make_per_q_v_builder_for_tile: tt_head_correction=True "
                "needs kgrid (the mini-BZ Voronoi cell is defined by the "
                "q-grid).")
        T = (np.asarray(tt_head_tensor) if tt_head_tensor is not None else
             _tt_head_tensor(
                 bvec=bvec_f, cell_volume=cell_volume, sys_dim=sys_dim, kgrid=kgrid))
        if T.shape != (3, 3):
            raise ValueError(f"TT head tensor must be 3x3, got {T.shape}")
        if U_f is not None:
            T = U_f @ T @ U_f.conj().T
        # Bare (T) -> the same "v(q+G)/Ω_cell already applied" convention
        # compute_v_q_per_G's output carries (vcoul.base.CoulombKernel's
        # own Protocol docstring) — divide by cell_volume ONCE, here, not
        # inside the shared vcoul estimator (whose contract is explicitly
        # bare, matching minibz_average/minibz_moment_tensor).
        _tt_correction_value = complex(T[i, j] / float(cell_volume))

    geom_key = (
        bvec_f.tobytes(), float(cell_volume), int(sys_dim),
        None if vcoul_cutoff_ry is None else float(vcoul_cutoff_ry),
        None if bdot_f is None else bdot_f.tobytes(), float(eps_K2),
        None if U_f is None else (U_f.dtype.str, U_f.tobytes()),
        v_head_fn,
    )
    builder_key = (int(mu_L), int(nu_L), geom_key, _tt_correction_value)
    try:
        cached_builder = _TILE_BUILDER_CACHE.get(builder_key)
    except TypeError:
        cached_builder = None
        builder_key = None
    if cached_builder is not None:
        return cached_builder

    def builder(q_irr_frac, gvec_components):
        if is_CC:
            v = compute_v_q_per_G(
                q_irr_frac, gvec_components,
                bvec=bvec_f, cell_volume=cell_volume,
                sys_dim=sys_dim, vcoul_cutoff_ry=vcoul_cutoff_ry,
                bdot=bdot_f, v_head_fn=v_head_fn,
            )                                                # (n_q, ngkmax) f64
            return v.astype(np.complex128)
        q_arr = np.asarray(q_irr_frac, dtype=np.float64)
        g_arr = np.asarray(gvec_components, dtype=np.float64)
        proj_key = (
            geom_key, q_arr.shape, g_arr.shape,
            hashlib.blake2b(q_arr.tobytes(), digest_size=16).digest(),
            hashlib.blake2b(g_arr.tobytes(), digest_size=16).digest(),
        )
        try:
            shared = _TT_PROJECTOR_CACHE.get(proj_key)
        except TypeError:
            shared = None
            proj_key = None
        if shared is None:
            v = compute_v_q_per_G(
                q_irr_frac, gvec_components,
                bvec=bvec_f, cell_volume=cell_volume,
                sys_dim=sys_dim, vcoul_cutoff_ry=vcoul_cutoff_ry,
                bdot=bdot_f, v_head_fn=v_head_fn,
            )                                                # (n_q, ngkmax) f64
            # K_cart[q, a, g] = sum_b bvec[b, a] · (q + G)[q, b, g]
            qG_frac = q_arr[:, :, None] + g_arr
            K_cart = np.einsum('ba,qbg->qag', bvec_f, qG_frac)
            K2 = np.sum(K_cart * K_cart, axis=1)             # (n_q, ngkmax)
            is_gamma_slot = K2 <= eps_K2                     # unique (q=Γ,G=0)
            t_full = transverse_projector(np.moveaxis(K_cart, 1, -1), K2, eps_K2=eps_K2)
            if U_f is not None:
                # The fit basis's kernel U d Uᴴ (channels c = Σ_i U_ci j_i).
                t_full = np.einsum('ai,qgik,bk->qgab', U_f, t_full, U_f.conj())
            shared = (v, t_full, is_gamma_slot)
            if proj_key is not None:
                if len(_TT_PROJECTOR_CACHE) >= 8:
                    _TT_PROJECTOR_CACHE.pop(next(iter(_TT_PROJECTOR_CACHE)))
                _TT_PROJECTOR_CACHE[proj_key] = shared
        v, t_full, is_gamma_slot = shared
        t = t_full[:, :, i, j]
        # Assemble the positive transverse-projector weight first so the
        # finite-q body and optional mini-BZ replacement share one, and only
        # one, Coulomb-gauge spatial-metric sign below.  Stored currents use
        # j^i = Psi† alpha^i Psi; no vertex or Sigma contraction compensates
        # this propagator sign.
        v_t = (v * t).astype(np.complex128)
        if _tt_correction_value is not None:
            v_t = np.where(is_gamma_slot, _tt_correction_value, v_t)
        return tt_metric_sign * v_t

    if builder_key is not None:
        if len(_TILE_BUILDER_CACHE) >= 32:
            _TILE_BUILDER_CACHE.pop(next(iter(_TILE_BUILDER_CACHE)))
        _TILE_BUILDER_CACHE[builder_key] = builder
    return builder


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _bispinor_qgrid_policy(*, sym, kgrid):
    """ONE measured q-row policy for every bispinor consumer (CC, TT, one-leg).

    A ferromagnet's policy contains no antiunitary rows; no tile may fall
    back to the raw ``sym.sym_idx_q`` table and take a second TRS decision.
    A pure function of ``sym`` and the q-grid, so the CC tile computed at
    fit time and the TT tiles computed at V_q time share it exactly.
    """
    from .qgrid_symmetry import qgrid_trs_policy_for
    return qgrid_trs_policy_for(
        sym=sym,
        irr_idx_q=np.asarray(sym.irr_idx_q, dtype=np.int32),
        sym_idx_q=np.asarray(sym.sym_idx_q, dtype=np.int32),
        kgrid=tuple(kgrid),
        n_sym_spatial=int(np.asarray(sym.sym_matrices).shape[0]),
        context="bispinor V / one-leg",
    )


def _bispinor_tile_spec(mu_L, nu_L, *, zeta_C, zeta_T, use_ibz_C, use_ibz_T,
                        bvec, cell_volume, sys_dim, vcoul_cutoff_ry, bdot,
                        kgrid, fft_grid, tt_head_correction, tt_head_tensor,
                        bgw_v_grid_fn, n_rmu_C, n_rmu_T, verbose, print_fn,
                        current_basis_rows, v_head_fn):
    """One unique tile's ζ sources, v(q+G) builder and one-leg action.

    ``zeta_C``/``zeta_T[i]`` are ζ sources: a ``ZetaLoader`` on the ζ file, or
    the fit's in-memory ``isdf.zeta_mubatch.ZetaG`` (the CC tile only).
    """
    same_zeta = (mu_L == nu_L)
    is_CC = (mu_L == 0 and nu_L == 0)
    # CC tile: charge-centroid orbit closure.  TT tiles: transverse-
    # centroid orbit closure.  These are independent; either may
    # fall back to full-BZ if its centroid set isn't orbit-closed.
    use_ibz = use_ibz_C if is_CC else use_ibz_T
    v_builder = _make_per_q_v_builder_for_tile(
        mu_L=mu_L, nu_L=nu_L,
        bvec=bvec, cell_volume=cell_volume, sys_dim=sys_dim,
        vcoul_cutoff_ry=vcoul_cutoff_ry, bdot=bdot,
        kgrid=kgrid, tt_head_correction=tt_head_correction,
        tt_head_tensor=tt_head_tensor,
        current_U=None if is_CC else current_basis_rows,
        v_head_fn=v_head_fn,
    )
    # BGW vcoul overlay only meaningful on the CC tile; transverse
    # tiles are pure projector applications.  Wrap the builder.
    if is_CC and bgw_v_grid_fn is not None:
        _base = v_builder
        nx, ny, nz = (int(s) for s in fft_grid)

        def _v_builder_with_bgw(q_irr_frac, gvec_components,
                                 _base=_base, nx=nx, ny=ny, nz=nz):
            v = np.asarray(_base(q_irr_frac, gvec_components))
            for qi in range(q_irr_frac.shape[0]):
                v_full = np.asarray(
                    bgw_v_grid_fn(tuple(q_irr_frac[qi]))).reshape(-1)
                miller = gvec_components[qi]
                flat = ((miller[0] % nx) * ny * nz
                          + (miller[1] % ny) * nz
                          + (miller[2] % nz))
                v_at = v_full[flat]
                v[qi] = np.where(v_at != 0.0, v_at, v[qi])
            return v
        v_builder = _v_builder_with_bgw

    if verbose and jax.process_index() == 0:
        log.debug(f"  [bispinor g-flat] tile "
                 f"{UNIQUE_TILES.index((mu_L, nu_L)) + 1}/{len(UNIQUE_TILES)} "
                 f"(μ_L={mu_L}, ν_L={nu_L})  "
                 f"n_rmu_L={n_rmu_C if mu_L == 0 else n_rmu_T} "
                 f"n_rmu_R={n_rmu_C if nu_L == 0 else n_rmu_T}  "
                 f"same_zeta={same_zeta}  use_ibz={use_ibz}")
    polar = same_zeta and mu_L != 0 and use_ibz
    return dict(
        L=zeta_C if mu_L == 0 else zeta_T[mu_L - 1],
        R=(None if same_zeta
           else (zeta_C if nu_L == 0 else zeta_T[nu_L - 1])),
        v_per_G_builder=v_builder, is_charge_cc=is_CC,
        # g0 is a one-leg zeta coefficient, so diagonal tiles are its sole
        # producer.  On the transverse IBZ path each streamed source
        # component returns its contributions to all three target
        # Cartesian channels; only those three small carriers are
        # accumulated.
        write_g0=same_zeta,
        one_leg_action="polar" if polar else "scalar",
        source_component=mu_L - 1 if polar else None,
        component_basis=current_basis_rows,
        timing_label=tile_dataset_name(mu_L, nu_L),
        use_ibz=use_ibz)


@lru_cache(maxsize=8)
def _cartesian_tt_rotate_kernel(shardings):
    """Cached JIT for ``U^H V_fit U`` over the six unique TT tiles (ppermute transpose, 0 all-gather)."""
    from common.collectives import transpose_xy
    names = UNIQUE_TILES[1:]
    mesh_xy = None
    if shardings and isinstance(shardings[0], NamedSharding):
        spec = tuple(shardings[0].spec)
        m = shardings[0].mesh
        if (len(spec) >= 2 and spec[-2:] == ("x", "y")
                and m.shape.get("x") == m.shape.get("y") and m.size > 1):
            mesh_xy = m

    def rotate(u_mat, *V):
        tiles = dict(zip(names, V))

        def fit_tile(a, b):
            if a <= b:
                return tiles[(a, b)]
            return jnp.conj(transpose_xy(tiles[(b, a)], mesh_xy))

        full = {(a, b): fit_tile(a, b) for a in (1, 2, 3) for b in (1, 2, 3)}
        out = []
        for i, j in names:
            acc = None
            for a in (1, 2, 3):
                for b in (1, 2, 3):
                    w = jnp.conj(u_mat[a - 1, i - 1]) * u_mat[b - 1, j - 1]
                    term = w * full[(a, b)]
                    acc = term if acc is None else acc + term
            out.append(acc)
        return tuple(out)

    return jax.jit(rotate, out_shardings=shardings)


def _cartesian_tt_results(results, current_basis_rows):
    """The six TT tiles in the fit basis → Cartesian: V = Uᴴ V_fit U.

    ``results`` follows ``UNIQUE_TILES[1:]``.  Channel c's ζ fits
    Σ_i U_ci j_i, so V_ij = Σ_ab conj(U_ai) V_fit^{ab} U_bj with
    V_fit^{ba} = V_fit^{ab}ᴴ on the centroid axes; the g0 carriers are
    returned in the fit basis (their channel c is component c's one-leg ζ, which
    ``photon_direct_head.packed_gamma_vectors`` rotates into Cartesian rows).
    Cartesian fits (``current_basis_rows`` None) are returned untouched.
    """
    U = current_basis_rows
    if U is None:
        return results
    shardings = tuple(r[0].sharding for r in results)
    kernel = _cartesian_tt_rotate_kernel(shardings)
    u_arr = np.asarray(U, dtype=np.complex128)
    if shardings and isinstance(shardings[0], NamedSharding):
        from common.collectives import device_put_process_local
        u_dev = device_put_process_local(u_arr, NamedSharding(shardings[0].mesh, P()))
    else:
        u_dev = jnp.asarray(u_arr)
    V = kernel(u_dev, *(r[0] for r in results))
    return [(v, r[1]) for v, r in zip(V, results)]


class ParkedVTiles:
    """V tiles formed from a fit's in-memory ζ, parked on host until V_q.

    The four-current V_q used to close each Z store after its fit, write the
    ζ file for it and read the file back (CrI3 6×6 40 Ry: 6.3 s of a 217 s
    run for the charge alone; VI3 12×12 bispinor: 535 GB of charge ζ and
    3 × 187 GB of ζ_T).  Instead the tiles are contracted from the Z stores
    while they are live and wait on host across the rest of the ISDF stage,
    so the device budget the next fit was planned with is untouched.  The
    host bytes are committed before the next fit measures MemAvailable for
    its own Z stores, and warned here (one line) if this rank's share cannot
    hold them (the CC tile is Q·μ²·16/P per rank: 1.5 GB/rank at VI3 12×12
    P16, μ 3200).  ``capture`` names the restart pre-unfold offer the tile's
    producer made (``restart_q_storage``); :meth:`restore` re-offers it, so
    the restart writer sees the hand-off it sees on the file route.
    """

    def __init__(self, results, *, capture=None, what="V tiles", print_fn=print):
        from common import collectives
        from common.gpu_utils import host_bytes_per_process
        from .restart_q_storage import take_pre_unfold

        seen_spills: dict[int, object] = {}

        def park(arr):
            if arr is None:
                return None
            aid = id(arr)
            if aid in seen_spills:
                return seen_spills[aid]
            sp = collectives.spill_to_host(arr, delete=True)
            seen_spills[aid] = sp
            return sp

        def local_bytes(arr):
            return 0 if arr is None else sum(
                int(sh.data.nbytes) for sh in arr.addressable_shards)

        cap = None if capture is None else take_pre_unfold(capture)
        # The capture's block is the first tile's V itself on this path;
        # park it separately only when it is not.
        same = [cap is not None and cap.X_ibz is V for V, _ in results]
        need = sum(local_bytes(V) + local_bytes(g0) for V, g0 in results) + (
            0 if cap is None or any(same) else local_bytes(cap.X_ibz))
        have = host_bytes_per_process()
        if need > have:
            from lxkit import memory
            memory.admit(f"four-current V_q host park ({what})",
                         memory.priced(need, "closed form"), have, local=True,
                         device=False)
        log.debug(f"  μ-batch V_q: {what} parked on host, {need / 1e9:.2f} "
                 f"GB/rank of a {have / 1e9:.1f} GB host share")
        self._tiles = [(park(V), park(g0)) for V, g0 in results]
        self._cap = cap
        self._cap_tile = next((i for i, hit in enumerate(same) if hit), None)
        self._X = (None if cap is None or self._cap_tile is not None
                   else park(cap.X_ibz))

    def restore(self):
        """``[(V, g0 or None), ...]`` back on device; the capture re-offered."""
        import dataclasses
        from common.collectives import restore_from_host
        from .restart_q_storage import _SINK
        back = lambda h: None if h is None else restore_from_host(h)
        out = [(back(V), back(g0)) for V, g0 in self._tiles]
        if self._cap is not None:
            X = (out[self._cap_tile][0] if self._cap_tile is not None
                 else back(self._X))
            _SINK[-1][self._cap.name] = dataclasses.replace(self._cap, X_ibz=X)
        self._tiles = self._X = self._cap = None
        return out


class BispinorFitV:
    """What the fits hand the four-current V_q in place of the ζ files.

    ``cc`` is the CC tile formed from the charge fit's live ζ, ``tt`` the six
    TT tiles formed from the current fit's three live ζ in one pass; either
    is ``None`` when that family was accepted for reuse, and its tiles are
    then formed from its ζ files.  ``path`` is the charge ζ file's path
    (written only for restart or reuse).
    """

    def __init__(self, path):
        self.path = str(path)
        self.cc: ParkedVTiles | None = None
        self.tt: ParkedVTiles | None = None
        self.n_rmu_T: int | None = None


#: The resident V of this process, by the path its file would have had (one
#: entry: a run builds its V once).  :func:`bispinor_v_source` resolves it.
_RESIDENT_V: dict = {}
_RESIDENT_GENERATION = [0]


@lru_cache(maxsize=16)
def _reader_carrier_kernel(mesh_xy, n_L: int, n_R: int, c_L: int, c_R: int):
    """Cached JIT for logical-block clip + zero-pad to carrier extent."""
    def form(v):
        return jnp.pad(v[:, :n_L, :n_R], ((0, 0), (0, c_L - n_L), (0, c_R - n_R)))
    return jax.jit(form, out_shardings=NamedSharding(mesh_xy, P(None, 'x', 'y')))


@lru_cache(maxsize=16)
def _reshard_tile_kernel(mesh_xy, partition_spec):
    """Cached identity reshard kernel for :meth:`ResidentBispinorV.tile`."""
    return jax.jit(lambda v: v, out_shardings=NamedSharding(mesh_xy, partition_spec))


def _reader_carrier(V, logical, carrier, mesh_xy):
    """``V`` as :class:`file_io.restart_bundle.BispinorVqReader` reads it back
    from the file: the logical ``(n_L, n_R)`` block, zero-filled to the
    reader's carrier extent, at ``P(None,'x','y')``."""
    (n_L, n_R), (c_L, c_R) = logical, carrier
    want = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    if tuple(V.shape[1:]) == (c_L, c_R) and (n_L, n_R) == (c_L, c_R) and V.sharding == want:
        return V
    return _reader_carrier_kernel(mesh_xy, int(n_L), int(n_R), int(c_L), int(c_R))(V)


class ResidentBispinorV:
    """The seven unique tiles of :func:`compute_V_q_bispinor_g_flat_to_h5`, held in the process.

    With ``write_restart_tensors = false`` the run promises that ``tmp/``
    stays empty (``gw.gw_output.restart_tensor_writes_enabled``), and no later
    run can resume from it, so the four-current V is not written.  Each tile
    waits on host (``common.collectives.spill_to_host``) in the layout
    :class:`file_io.restart_bundle.BispinorVqReader` would return from the
    file, with the q-IBZ tables and centroid hash the file would carry.  The
    reader accepts this object in place of the path, so every consumer gets
    the file's tiles bit for bit.  ``label`` is the path the file would have
    had; :meth:`digest` is the content identity that stands in for the file's
    sha256 (the photon bank's Coulomb resource).
    """

    def __init__(self, label, *, mesh_xy, kgrid, n_rmu_C, n_rmu_T, n_q_total):
        self.label = str(label)
        self.mesh = mesh_xy
        self.kgrid = tuple(int(x) for x in kgrid)
        self.n_rmu_C, self.n_rmu_T = int(n_rmu_C), int(n_rmu_T)
        self.n_q_total = int(n_q_total)
        self.q_tables, self.q_headers = {}, {}
        self.policy = None
        _RESIDENT_GENERATION[0] += 1
        #: Process-local generation: the host caches of the packed V key on it.
        self.generation = _RESIDENT_GENERATION[0]
        self._tiles = {}
        self._digest = None

    def __str__(self):
        return self.label

    def add_tile(self, mu_L, nu_L, V, *, tables, closure_verdict):
        """Hold one unique tile and its family's tables, as the file stamp would."""
        from common.collectives import spill_to_host
        from runtime.padding import padded_mu_axis
        from symmetry_maps import QIRR_FORMAT_VERSION, QirrHeader, validate_qirr_tables
        name = tile_dataset_name(mu_L, nu_L)
        closure_verdict.raise_if_not_closed(f"resident bispinor V {name!r} refuses q_irr storage")
        _, n_L, n_R = _tile_logical_shape(mu_L, nu_L, n_q_total=self.n_q_total,
                                          n_rmu_C=self.n_rmu_C, n_rmu_T=self.n_rmu_T)
        _require_tile_carrier(V, name=name, logical_shape=(self.n_q_total, n_L, n_R))
        n_mu = n_L                      # unique tiles are square in one family
        can = tables.logical(n_mu).canonical()
        header = QirrHeader(
            q_storage=validate_qirr_tables(can, self.n_q_total, n_mu),
            format_version=int(QIRR_FORMAT_VERSION), n_q_on_disk=self.n_q_total,
            n_q_full=can.n_q_full, n_mu=n_mu, n_rmu_logical=n_mu,
            centroid_hash=closure_verdict.centroid_hash, table_hash=can.digest(),
            closure_verdict=closure_verdict.as_attr(),
            closure_worst_residual=float(closure_verdict.worst_residual),
            closure_tol=float(closure_verdict.tol), data_ready=True, provenance={})
        family = int(mu_L != 0)
        if family in self.q_tables and (
                self.q_tables[family].digest() != header.table_hash
                or self.q_headers[family].centroid_hash != header.centroid_hash):
            raise ValueError("V tiles disagree on their family symmetry tables.")
        if can.n_q_ibz != self.n_q_total or can.n_q_full != int(np.prod(self.kgrid)):
            raise ValueError("Bispinor V q-IBZ tables disagree with its geometry.")
        self.q_tables[family], self.q_headers[family] = can, header
        carrier = (padded_mu_axis(n_L, self.mesh).carrier, padded_mu_axis(n_R, self.mesh).carrier)
        self._tiles[name] = spill_to_host(_reader_carrier(V, (n_L, n_R), carrier, self.mesh))

    def seal(self, policy):
        """All seven tiles held: publish this V for its path."""
        missing = [tile_dataset_name(*p) for p in UNIQUE_TILES
                   if tile_dataset_name(*p) not in self._tiles]
        if missing:
            raise RuntimeError(f"resident bispinor V lacks tiles {missing}")
        self.policy = dict(policy or {})
        _RESIDENT_V[os.path.abspath(self.label)] = self

    def tile(self, name, mesh_xy, partition_spec):
        """One unique tile on the devices, as ``SlabIO.read_slab`` returns it."""
        from common.collectives import restore_from_host
        value = restore_from_host(self._tiles[name])
        want = NamedSharding(mesh_xy, partition_spec)
        if value.sharding == want:
            return value
        return _reshard_tile_kernel(mesh_xy, partition_spec)(value)

    def digest(self):
        """Content identity, the same string on every rank (collective).

        The Coulomb policy and a device digest of each tile
        (``gw.response_bank.operator_digest``): deterministic for the same
        inputs and process mesh, where the file route hashes the file."""
        if self._digest is None:
            from .response_bank import operator_digest
            words = ["resident-bispinor-v1", json.dumps(self.policy, sort_keys=True, default=str)]
            for pair in UNIQUE_TILES:
                name = tile_dataset_name(*pair)
                words.append(name + ":" + operator_digest(
                    self.tile(name, self.mesh, P(None, 'x', 'y')), self.mesh, cache=False))
            self._digest = hashlib.sha256("\n".join(words).encode()).hexdigest()
        return self._digest


def bispinor_v_source(path):
    """What the run's V consumers open: the resident V published for ``path``, or ``path``."""
    return _RESIDENT_V.get(os.path.abspath(os.fspath(path)), path)


def forget_resident_bispinor_v(path):
    """Drop a resident V for ``path`` (a file now owns it, or a restart reads one)."""
    _RESIDENT_V.pop(os.path.abspath(os.fspath(path)), None)


def _bispinor_ibz(sym, centroid_idx, kgrid, lattice, context):
    from .v_q_g_flat import _resolve_ibz_q_list
    if sym is None:
        raise ValueError("Bispinor V requires q-IBZ storage; rerun with symmetry enabled.")
    use_ibz = _resolve_ibz_q_list(
        sym=sym, centroid_indices=centroid_idx, kgrid=kgrid, lattice=lattice,
        context=context, return_resolution=True)[6]
    if not use_ibz:
        raise ValueError("Bispinor V requires two orbit-closed centroid families.")
    return use_ibz


def compute_bispinor_cc_tile(
    zeta_C, *, mesh_xy: Mesh, kgrid, fft_grid, bvec: np.ndarray,
    cell_volume: float, sys_dim: int, n_rmu_C: int,
    bare_coulomb_cutoff_ry: float | None = None,
    bdot: np.ndarray | None = None, g_chunk: int | None = None,
    sym=None, centroid_C_idx: np.ndarray | None = None,
    centroid_lattice_C=None,
    mc_average_vcoul_body: bool,
    print_fn=print, verbose: bool = True,
) -> ParkedVTiles:
    """The CC tile of :func:`compute_V_q_bispinor_g_flat_to_h5`, from the
    charge fit's in-memory ζ (``zeta_C``: a ``ZetaG``), parked on host."""
    from .v_q_g_flat import _compute_V_q_g_flat_tiles, v_head_fn_in_V
    lat_C = fft_grid if centroid_lattice_C is None else centroid_lattice_C
    use_ibz_C = _bispinor_ibz(sym, centroid_C_idx, kgrid, lat_C,
                              "bispinor charge V")
    spec = _bispinor_tile_spec(
        0, 0, zeta_C=zeta_C, zeta_T=(None, None, None),
        use_ibz_C=use_ibz_C, use_ibz_T=False, bvec=bvec,
        cell_volume=cell_volume, sys_dim=sys_dim,
        vcoul_cutoff_ry=bare_coulomb_cutoff_ry, bdot=bdot, kgrid=kgrid,
        fft_grid=fft_grid, tt_head_correction=False, tt_head_tensor=None,
        bgw_v_grid_fn=None, n_rmu_C=n_rmu_C, n_rmu_T=0, verbose=verbose,
        print_fn=print_fn, current_basis_rows=None,
        v_head_fn=v_head_fn_in_V(
            mc_average_vcoul_body=mc_average_vcoul_body, sys_dim=sys_dim,
            kgrid=kgrid, bvec=bvec, cell_volume=cell_volume))
    results = _compute_V_q_g_flat_tiles(
        [spec], kgrid=kgrid, fft_grid=fft_grid, mesh_xy=mesh_xy,
        g_chunk=g_chunk, sym=sym, centroid_indices=centroid_C_idx,
        centroid_lattice=lat_C,
        qgrid_policy=_bispinor_qgrid_policy(sym=sym, kgrid=kgrid),
        verbose=verbose,
        consume_fit_factor=True)
    return ParkedVTiles(results, capture="V_qmunu", what="the CC tile",
                        print_fn=print_fn)


def compute_bispinor_tt_tiles(
    zeta_T, *, mesh_xy: Mesh, kgrid, fft_grid, bvec: np.ndarray,
    cell_volume: float, sys_dim: int, n_rmu_T: int,
    bare_coulomb_cutoff_ry: float | None = None,
    bdot: np.ndarray | None = None, g_chunk: int | None = None,
    sym=None, centroid_T_idx: np.ndarray | None = None,
    centroid_lattice_T=None,
    tt_head_correction: bool = False,
    current_basis_rows=None,
    mc_average_vcoul_body: bool,
    print_fn=print, verbose: bool = True,
) -> ParkedVTiles:
    """The six TT tiles of :func:`compute_V_q_bispinor_g_flat_to_h5`, from the
    current fit's three in-memory ζ (``ZetaG``) in ONE pass over the G tiles
    (``isdf.zeta_mubatch.contract_v_group``), parked on host."""
    from .v_q_g_flat import _compute_V_q_g_flat_tiles, v_head_fn_in_V
    lat_T = fft_grid if centroid_lattice_T is None else centroid_lattice_T
    use_ibz_T = _bispinor_ibz(sym, centroid_T_idx, kgrid, lat_T,
                              "bispinor current V")
    tt_head_tensor = (_tt_head_tensor(
        bvec=bvec, cell_volume=cell_volume, sys_dim=sys_dim, kgrid=kgrid)
        if tt_head_correction else None)
    v_head_fn = v_head_fn_in_V(
        mc_average_vcoul_body=mc_average_vcoul_body, sys_dim=sys_dim,
        kgrid=kgrid, bvec=bvec, cell_volume=cell_volume)
    specs = [_bispinor_tile_spec(
        mu_L, nu_L, zeta_C=None, zeta_T=tuple(zeta_T), use_ibz_C=False,
        use_ibz_T=use_ibz_T, bvec=bvec, cell_volume=cell_volume,
        sys_dim=sys_dim, vcoul_cutoff_ry=bare_coulomb_cutoff_ry, bdot=bdot,
        kgrid=kgrid, fft_grid=fft_grid, tt_head_correction=tt_head_correction,
        tt_head_tensor=tt_head_tensor, bgw_v_grid_fn=None, n_rmu_C=0,
        n_rmu_T=n_rmu_T, verbose=verbose, print_fn=print_fn,
        current_basis_rows=current_basis_rows, v_head_fn=v_head_fn)
        for (mu_L, nu_L) in UNIQUE_TILES[1:]]
    results = _compute_V_q_g_flat_tiles(
        specs, kgrid=kgrid, fft_grid=fft_grid, mesh_xy=mesh_xy,
        g_chunk=g_chunk, sym=sym, centroid_indices=centroid_T_idx,
        centroid_lattice=lat_T,
        qgrid_policy=_bispinor_qgrid_policy(sym=sym, kgrid=kgrid),
        verbose=verbose)
    results = _cartesian_tt_results(results, current_basis_rows)
    return ParkedVTiles(results, what="the six TT tiles", print_fn=print_fn)


def compute_V_q_bispinor_g_flat_to_h5(
    *,
    zeta_C_loader,                              # ZetaLoader, charge ζ (G-flat)
    zeta_T_loaders: tuple,                      # length-3 ZetaLoader, μ_L=1,2,3 (G-flat)
    output_h5_path: Path | str,
    mesh_xy: Mesh,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    bvec: np.ndarray,
    cell_volume: float,
    sys_dim: int,
    n_rmu_C: int,
    n_rmu_T: int,
    bare_coulomb_cutoff_ry: float | None = None,
    bdot: np.ndarray | None = None,
    g_chunk: int | None = None,
    bgw_v_grid_fn=None,                         # only meaningful for the CC tile
    print_fn=print,
    verbose: bool = True,
    # IBZ cascade plumbing (default disabled — must opt in via gw_init).
    sym=None,
    centroid_C_idx: np.ndarray | None = None,
    centroid_T_idx: np.ndarray | None = None,
    centroid_lattice_C=None,
    centroid_lattice_T=None,
    use_ibz: bool = False,
    # Bispinor TT (transverse-transverse) q=Γ, G=0 mini-BZ head correction
    # (default off — every existing deck's TT tiles are byte-identical).
    # See _make_per_q_v_builder_for_tile's tt_head_correction docstring.
    tt_head_correction: bool = False,
    cc_tile: "ParkedVTiles | None" = None,
    tt_tiles: "ParkedVTiles | None" = None,
    current_basis_rows=None,
    mc_average_vcoul_body: bool,
    policy: dict | None = None,
    resident: bool = False,
) -> tuple["Path | ResidentBispinorV", tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Stream the 7 unique bispinor V_q^{μ_L, ν_L} tiles to HDF5 via the
    G-flat per-q + G-chunked path.

    Each tile shares the same orchestration as the scalar charge V_q —
    one q at a time, one per-tile ``v(q+G)`` table, contract via the
    G-chunked kernel into ``(n_q_full, n_rmu_L, n_rmu_R)``, write the
    tile, free the buffer.  Sharing comes from
    :func:`gw.v_q_g_flat._compute_V_q_g_flat_one_tile`; this function
    is just the 7-tile loop + per-tile HDF5 plumbing.

    Each centroid family follows its resolved full-BZ/IBZ path.  The returned
    four-channel tuple is the derived literal-G=0 view produced at the same
    projection seam as V.  It is not persisted beside V: canonical
    ``zeta_q_G`` remains the sole source of truth.  On an IBZ source, the
    symmetry service reconstructs the exact parent G coefficient and applies
    the scalar or polar-vector action; the writer owns no q map, centroid
    action or Cartesian rotation.

    The reader :class:`BispinorVqReader` opens this on-disk format.

    ``cc_tile`` (:func:`compute_bispinor_cc_tile`) and ``tt_tiles``
    (:func:`compute_bispinor_tt_tiles`) supply tiles formed from the fits'
    in-memory ζ; the matching loaders are then unused.

    ``resident = True`` (``write_restart_tensors = false``) writes nothing:
    the tiles go to a :class:`ResidentBispinorV` labelled ``output_h5_path``,
    published for that path and returned in place of it.
    """
    import contextlib
    from file_io.commit_state import open_h5_settled
    from file_io.slab_io import SlabIO
    from .v_q_g_flat import _compute_V_q_g_flat_tiles, v_head_fn_in_V

    output_h5_path = Path(output_h5_path)
    forget_resident_bispinor_v(output_h5_path)
    if tt_tiles is None and len(zeta_T_loaders) != 3:
        raise ValueError(
            f"zeta_T_loaders must be length 3 (μ_L=1,2,3); "
            f"got {len(zeta_T_loaders)}.")
    # Each family stores its canonical q parents with its own centroid tables.
    from .v_q_g_flat import _resolve_ibz_q_list

    if not use_ibz or sym is None:
        raise ValueError("Bispinor V requires q-IBZ storage; rerun with symmetry enabled.")
    lat_C = fft_grid if centroid_lattice_C is None else centroid_lattice_C
    lat_T = fft_grid if centroid_lattice_T is None else centroid_lattice_T
    _ibz_C = _resolve_ibz_q_list(
        sym=sym, centroid_indices=centroid_C_idx, kgrid=kgrid, lattice=lat_C,
        context="bispinor charge V", return_resolution=True)
    _ibz_T = _resolve_ibz_q_list(
        sym=sym, centroid_indices=centroid_T_idx, kgrid=kgrid, lattice=lat_T,
        context="bispinor current V", return_resolution=True)
    _use_ibz_C, _use_ibz_T = _ibz_C[6], _ibz_T[6]
    if not (_use_ibz_C and _use_ibz_T):
        raise ValueError("Bispinor V requires two orbit-closed centroid families.")
    nq_total = len(_ibz_C[1])
    if len(_ibz_T[1]) != nq_total:
        raise ValueError("Bispinor V families disagree on q-IBZ rows.")
    held = (ResidentBispinorV(output_h5_path, mesh_xy=mesh_xy, kgrid=kgrid, n_rmu_C=n_rmu_C,
                              n_rmu_T=n_rmu_T, n_q_total=nq_total) if resident else None)

    # ONE measured q-row policy for every bispinor consumer (the CC tile of
    # ``cc_tile`` was formed under the same one: a pure function of sym).
    qgrid_policy = _bispinor_qgrid_policy(sym=sym, kgrid=kgrid)

    tt_g0 = None
    g0_by_channel: list[jax.Array | None] = [None, None, None, None]
    tt_head_tensor = (_tt_head_tensor(
        bvec=bvec, cell_volume=cell_volume, sys_dim=sys_dim, kgrid=kgrid)
        if tt_head_correction else None)
    v_head_fn = v_head_fn_in_V(
        mc_average_vcoul_body=mc_average_vcoul_body, sys_dim=sys_dim,
        kgrid=kgrid, bvec=bvec, cell_volume=cell_volume)

    def _tile_spec(mu_L, nu_L):
        return _bispinor_tile_spec(
            mu_L, nu_L, zeta_C=zeta_C_loader, zeta_T=zeta_T_loaders,
            use_ibz_C=_use_ibz_C, use_ibz_T=_use_ibz_T, bvec=bvec,
            cell_volume=cell_volume, sys_dim=sys_dim,
            vcoul_cutoff_ry=bare_coulomb_cutoff_ry, bdot=bdot, kgrid=kgrid,
            fft_grid=fft_grid, tt_head_correction=tt_head_correction,
            tt_head_tensor=tt_head_tensor, bgw_v_grid_fn=bgw_v_grid_fn,
            n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T, verbose=verbose,
            print_fn=print_fn, current_basis_rows=current_basis_rows,
            v_head_fn=v_head_fn)

    expected_bytes = sum(
        int(np.prod(_tile_logical_shape(
            mu_L, nu_L, n_q_total=nq_total, n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T)))
        * np.dtype(V_QMUNU_TILE_DTYPE).itemsize
        for (mu_L, nu_L) in UNIQUE_TILES
    )
    pending_stamps: list[tuple[str, bool, int]] = []

    # Hold ONE collective SlabIO(mode="w") session across metadata attrs, all
    # 7 unique tiles, and all 4 photon G=0 vectors (eliminating ~13 open/close
    # handle-churn cycles and prestriping the inode once up front).
    with contextlib.ExitStack() as io_stack:
        if held is None:
            io = io_stack.enter_context(
                SlabIO(output_h5_path, mode="w", mesh=mesh_xy,
                       expected_bytes=expected_bytes))
            io.write_attr("kgrid", np.asarray(kgrid, dtype=np.int64))
            io.write_attr("n_rmu_C", np.int64(n_rmu_C))
            io.write_attr("n_rmu_T", np.int64(n_rmu_T))
            io.write_attr("n_q_total", np.int64(nq_total))
        else:
            io = None

        # CC alone, then the six TT tiles as ONE group: each ζ_T is read once
        # per q-tile instead of once per tile that uses it (three times).
        for group in (UNIQUE_TILES[:1], UNIQUE_TILES[1:]):
            specs = [_tile_spec(mu_L, nu_L) for (mu_L, nu_L) in group]
            is_CC_group = group == ((0, 0),)
            use_ibz = specs[0]['use_ibz']
            parked = cc_tile if is_CC_group else tt_tiles
            if parked is not None:
                results = parked.restore()
            else:
                results = _compute_V_q_g_flat_tiles(
                    specs,
                    kgrid=kgrid, fft_grid=fft_grid,
                    mesh_xy=mesh_xy,
                    g_chunk=g_chunk,
                    sym=sym if use_ibz else None,
                    centroid_indices=((centroid_C_idx if is_CC_group else centroid_T_idx)
                                      if use_ibz else None),
                    centroid_lattice=(lat_C if is_CC_group else lat_T),
                    qgrid_policy=qgrid_policy,
                    verbose=verbose,
                )
                if not is_CC_group:
                    results = _cartesian_tt_results(results, current_basis_rows)
            for (mu_L, nu_L), s_tile, (V_acc, g0_acc) in zip(group, specs, results):
                same_zeta = (mu_L == nu_L)
                if (same_zeta and mu_L != 0 and _use_ibz_T
                        and g0_acc is not None):
                    tt_g0 = g0_acc if tt_g0 is None else tt_g0 + g0_acc
                    del g0_acc
                    g0_acc = None

                # Keep the literal-G=0 view in memory at its projection owner.
                # The transverse IBZ case is filled after its three source
                # components are rotated and accumulated by the symmetry service
                # below.
                if same_zeta and g0_acc is not None:
                    g0_by_channel[mu_L] = g0_acc

                name = tile_dataset_name(mu_L, nu_L)
                v_logical_shape = _tile_logical_shape(
                    mu_L, nu_L, n_q_total=nq_total, n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T)
                _require_tile_carrier(V_acc, name=name, logical_shape=v_logical_shape)
                if held is not None:
                    from symmetry_maps import QirrTables
                    table = _ibz_C if s_tile['is_charge_cc'] else _ibz_T
                    held.add_tile(mu_L, nu_L, V_acc,
                        tables=QirrTables(table[2], qgrid_policy.unfold_sym_idx, table[1],
                                          table[4], table[5], qgrid_policy.n_sym_spatial),
                        closure_verdict=table[7].verdict)
                    del V_acc, g0_acc
                    continue
                io.create_dataset(name, shape=v_logical_shape,
                                  dtype=V_QMUNU_TILE_DTYPE)
                io.write_slab(name, V_acc)
                io.sync_writes()
                del V_acc, g0_acc
                pending_stamps.append(
                    (name, bool(s_tile['is_charge_cc']), int(n_rmu_C if mu_L == 0 else n_rmu_T)))
            del results
        if tt_g0 is not None:
            g0_by_channel[1:] = [tt_g0[i] for i in range(3)]
        del tt_g0

        if any(vector is None for vector in g0_by_channel):
            raise RuntimeError("bispinor literal-G=0 projection did not produce four channels")
        if held is not None:
            from common.production_report import emit_milestone
            # The Gamma vectors are returned below; only a restart reads them
            # from the file (restart_bundle.read_photon_gamma).
            held.seal(policy)
            emit_milestone(
                "Assembled 4-current bare Coulomb V_q (in-memory)",
                details=(("tiles", f"7 tiles (CC + 6 TT), n_q = {int(nq_total)}, "
                                   f"n_mu_C = {int(n_rmu_C)}, n_mu_T = {int(n_rmu_T)}"),),
            )
            return held, tuple(g0_by_channel)
        for channel, vector in enumerate(g0_by_channel):
            name = f"photon_g0_vectors_{channel}"
            logical_mu = n_rmu_C if channel == 0 else n_rmu_T
            io.create_dataset(name, shape=(1, logical_mu), dtype=V_QMUNU_TILE_DTYPE)
            io.write_slab(name, vector[:1])

    barrier("bispinor_V_slab_io_closed")

    # Format, qirr stamps, canonical inventory and readiness receipt — ONE
    # rank-0 post-close open so all 7 tile stamps + receipt + inventory reuse
    # a single open h5py handle.  data_ready=True is deliberately the final mutation.
    from common.collectives import rank0_transaction

    def _stamp_and_publish_meta():
        from symmetry_maps import QirrTables, stamp_qirr_tensor
        with open_h5_settled(output_h5_path, "a") as f:
            for name, is_charge_cc, n_rmu_logical in pending_stamps:
                table = _ibz_C if is_charge_cc else _ibz_T
                stamp_qirr_tensor(
                    f, name,
                    tables=QirrTables(table[2], qgrid_policy.unfold_sym_idx, table[1],
                                      table[4], table[5], qgrid_policy.n_sym_spatial),
                    closure_verdict=table[7].verdict,
                    n_rmu_logical=n_rmu_logical,
                )
            if policy is not None:
                import uuid
                if V_QMUNU_RECEIPT_DATASET in f:
                    del f[V_QMUNU_RECEIPT_DATASET]
                f.create_dataset(V_QMUNU_RECEIPT_DATASET, data=json.dumps(
                    {**policy, "generation": uuid.uuid4().hex},
                    sort_keys=True))
            _publish_unique_tile_inventory(
                f, filename=output_h5_path, n_q_total=nq_total,
                n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T)

    rank0_transaction(
        output_h5_path,
        stage="v_q_bispinor_g_flat_tile_layout_meta",
        write=_stamp_and_publish_meta,
    )
    from common.production_report import emit_file_written
    emit_file_written(
        os.path.basename(str(output_h5_path)),
        os.path.abspath(str(output_h5_path)),
        dims=f"7 tiles (CC + 6 TT), n_q = {int(nq_total)}, "
             f"n_mu_C = {int(n_rmu_C)}, n_mu_T = {int(n_rmu_T)}",
    )
    return output_h5_path, tuple(g0_by_channel)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------
