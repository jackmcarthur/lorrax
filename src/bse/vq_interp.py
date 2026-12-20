"""Arbitrary-Q bare-exchange tile V_Q — F-scheme + b26p interpolation backend.

Production port of the validated reference implementation
``runs/MoS2/A_bse_w0_resolvent_2026-07-16/primer_response_study/``
``REFERENCE_arbitrary_q_vq.py`` (arbitrary_q_bse.md §§12-13, F_SCHEME_NOTE):
Tikhonov clean → Gaussian SR/LR kernel split → truncated-R stencil on the
cleaned SR tiles + ONE global b26p least-squares model of the long-range
form factors → closed-form assembly at any Q.  Arithmetic is preserved from
the reference (whose acceptance run reproduces the §13 pins to every printed
digit); this module adds the production seams:

  * ``prepare_coarse`` runs on-device q-BATCHED: the coarse q axis is
    sharded ``P(('x','y'))`` over all mesh devices and each device eighs +
    cleans + splits its own q-shard collective-free, in chunks with one
    local centroid-block copies (``auto`` = this batched native path; the
    distributed-FFI backends ``cusolvermp|scalapack|elpa`` stay available by
    explicit request for tiles too large to eigh replicated).
  * ``fit_lr_model`` keeps the small normal matrices (n_b ≤ 10)²
    replicated, while form factors, polynomial right-hand sides and fitted
    coefficients stay in the process's owned centroid blocks. The existing
    placement owner assembles only device-local coefficient shards.
  * ``make_eval_vq`` builds ONE jitted evaluator whose q-DEPENDENT data
    (target Q, the stencil-weight pseudo-inverse, the SR-tile stack, the
    fitted coefficients) are RUNTIME ARGUMENTS — never closure constants —
    so a whole Q-path is a single compile (the per-q-recompile lesson,
    PHASE2_LOG "Per-q recompile elimination").  Output tile is emitted at
    the loader's padded extent, sharded ``P('x','y')``.

THE PIPELINE (per-element math; μ = ISDF centroid, s_μ its fractional
coordinate, K = q+G Cartesian in bohr⁻¹, v = slab-truncated Coulomb):

  stage 1  ``prepare_coarse`` — offline, per coarse q_j, own frame:
    (a) Tikhonov clean WITHOUT forming Z:
            eigh: C_q = R diag(λ) R^H
            g_ε(λ) = λ² / (λ² + (ε_tik·λ_max)²)
            S_q    = R g_ε(λ) R^H                     (Hermitian, ~projector)
        so ζ_c = S_q ζ_stored and V_c = conj(S_q) V conj(S_q) — an analytic
        filter, NOT a hard cut (hard-cut projectors rotate freely inside
        C_q's gapless spectrum — Davis-Kahan; §12.3).
    (b) Gaussian SR/LR split per G channel:
            v_LR(K) = v(K) e^{−K²/4α²},   v_SR = v·(−expm1(−K²/4α²))
            V_SRc(q_j) = conj(S) [V_ref − V_LR] conj(S)
        LR confined to the FIXED Miller superset 𝒢(α) =
        {G : min_{q∈BZ, q_z=0} |q+G|² ≤ 4α² ln(1/ε_LR)}, intersected
        with the G_z channels the b26p model fits (``lr_fit_degrees``:
        an energy cutoff with a hard two-shell floor) — the rest are
        model-zero and contribute exact 0.0 (``lr_gset``).
    (c) phase-factored LR form-factor samples on 𝒢(α):
            F_μ(q_j;G) = e^{+2πi (q_j+G)·s_μ} (S_q ζ̃)_μ(q_j+G)
        (centroid winding phase carried analytically — the g0-winding cure).

  stage 2  ``fit_lr_model`` — ONE weighted LSQ over all coarse samples:
        M_μ(K_∥, G_z) ≈ Σ_b c_b[μ,G_z] (K_x/2α)^p (K_y/2α)^r,
        degree ladder {|G_z|=0:3, 1:2, 2:0, 3:0} → 26 complex coefficients
        per μ on a cell whose criterion stops at |G_z|=3; channels beyond
        the ladder enter at degree 0, one coefficient each
        TOTAL, weight w = v_LR(q+G) (the objective is then exactly
        ‖ΔA‖²_F of the LR tile factor A = ζ̃√v_LR).  Per-q normal blocks
        keep leave-one-out refits honest at O(n_b²).

  stage 3  ``eval_vq`` — cheap, per target Q, no solve / eigh / r_tot:
        w_j(Q) = e^{−2πi Q·R} · pinv(e^{−2πi q_j·R})       (nR7 stencil)
        V(Q)   = Σ_j w_j V_SRc(q_j)
               + conj(A) A^T,  A = e^{−2πi(Q+G)·s_μ} M_μ(Q+G) √v_LR(Q+G)

SCOPE — THE MODEL'S, NOT THE MODULE'S.  The b26p INTERPOLATION above is
slab-only (q_z = 0 coarse grids and slab-separable axes; the per-G_z channels
are exact nowhere else), and that half is ENFORCED by
:func:`slab_scope_violations`, from :func:`build_vq_evaluator` — the MODEL
build — before anything expensive.  It used to fire at load, and moved when
the refit below stopped being slab-bound; ``read_vq_payload`` still defaults
to ``require_slab=True`` and only the refit caller passes ``False``.  Both
The interpolation model needs FULL-BZ stored ζ (nq == nk); unfolding its
stored tiles through the canonical symmetry service remains separate work.
The refit needs only the producer's ζ metadata/solve stamp and the restart's
already-unfolded V gate, so IBZ-only ζ storage is legal on that route.

The ground-truth alternative (``--vq-mode=refit`` in ``bse.exciton_bands``)
— a per-Q ζ refit from htransform full-r wavefunctions — lives in this
module too (``refit_vq``): both are V_Q sources with one calling contract.
NOTHING IN THE REFIT IS 2-D: it contracts with whatever kernel
:func:`make_v_on_set` hands it, which on a ``sys_dim=3`` deck is the
PRODUCER's own Coulomb entry point, so it is the arbitrary-Q exchange a bulk crystal
runs and not merely a checking mode.  Which band window it fits ζ' on is the
caller's ``--refit-window`` choice, and that choice picks the gate —
:func:`refit_window_view` is where both are written down.

Do NOT "improve" the model with: literal/pinned real-space moments (refuted
twice, §12.2/§13.3), SVD learned multipoles (no low rank, §13.2), hard-cut
cleaning in the fit gauge (the q-fiber IS the cut edge, §13.1), multi-width
GTO ladders (conditioning, §13.2).
"""
from __future__ import annotations

from collections import OrderedDict
import os
from functools import lru_cache, partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import (agree_io_error, device_put_process_local,
                                device_put_process_tiles,
                                to_transpose_partner, transpose_xy)
from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                                 # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

from distrib_la import plan as linalg_plan                          # noqa: E402

# pipeline constants (§13.5 production shape; reference values verbatim)
ALPHA = 0.30          # Gaussian split width, 1/bohr; broad optimum ~1.5-2x dq
EPS_TIK = 1e-4        # relative Tikhonov filter width (fit gauge, §13.1)
EPS_LR = 1e-8         # Gaussian weight bound defining the LR G-superset
DEG_B26P = {0: 3, 1: 2, 2: 0, 3: 0}   # in-plane poly DEGREE per |G_z|
RIDGE = 1e-11         # normal-equation ridge (lr_prep.ChannelFit.RIDGE)
RY2MEV = 13605.693

# Which |G_z| channels the long-range model FITS -- see :func:`lr_fit_degrees`.
# ``DEG_B26P`` above is the degree LADDER (how rich the in-plane polynomial is
# per channel); it no longer decides WHICH channels exist.  Channels above its
# top entry enter at degree 0, one complex coefficient each.
E_CUT_FIT = 1.0       # Ry -- default channel-fitting cutoff (validated below)
FIT_SHELL_FLOOR = 2   # hard floor: |G_z| shells always fitted (umklapp roll)
FIT_FLOOR_MARGIN = 1e-6   # lifts the floor off exact equality at |n| = floor


def relF(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# Sharding that is legal for THIS deck's extents.  n_mu is a k-means output
# and nq is the BZ q-count; neither is rounded to the mesh here (bse_io rounds
# its own copy), so both refuse to shard on most decks.  See
# common/sharding_fit.py for the measured evidence and the durable fix.
from common.sharding_fit import fit_sharding as _ns              # noqa: E402

# The ζ file's PUBLIC API.  TOP-LEVEL name only: ``zeta_loader.loader`` would be
# a past-the-API edge and ``tools/lint/test_layering.py`` fails on those.  The
# ``ensure_on_path()`` above is what makes it resolvable in a bare launch.
from file_io.restart_bundle import read_vq_payload as _legacy_read_vq_payload
from common.log import get_logger, message

log = get_logger(__name__)
_LOGGER = log     # the module logger, where a local ``log`` shadows it


# ===========================================================================
# ζ transport — embedded ``zeta_vq_lr`` + fit metadata, legacy ``zeta_q.h5`` fallback
# ===========================================================================
class _BundleZetaVqLrTiles:
    """Lazy ``(nq_stored, mu_carrier, nG_lr)`` adapter over ``zeta_vq_lr/zeta`` in ``interactions.h5``.

    Matches the ``.shape`` / ``.read_q_slab(...)`` / ``__getitem__`` surface of
    ``file_io.restart_bundle._ZetaGTiles`` without opening ``zeta.h5`` / ``zeta_q.h5``.
    """

    def __init__(self, restart_file: str, meta: dict, *, mu_carrier: int, mesh: Mesh):
        self.path = os.fspath(restart_file)
        self._meta = dict(meta)
        self._mesh = mesh
        self.n_rmu_logical = int(meta["n_rmu_logical"])
        self.mu_carrier = int(mu_carrier)
        self.shape = (int(meta["n_q"]), int(mu_carrier), int(meta["nG_lr"]))
        self.dtype = np.dtype(meta["zeta_dtype"])

    def read_q_slab(self, q0: int, nq_slab: int, *, sharding):
        """Collectively read ``[q0 : q0 + nq_slab]`` onto ``P(None, ('x','y'), None)``."""
        from file_io.restart_bundle import read_zeta_vq_lr_q_slice
        from file_io.slab_io import SlabIO

        q0_i, nb_i = int(q0), int(nq_slab)
        if nb_i <= 0 or q0_i < 0 or q0_i + nb_i > self.shape[0]:
            raise IndexError(
                f"_BundleZetaVqLrTiles.read_q_slab: [{q0_i}:{q0_i + nb_i}] out of bounds "
                f"for n_q={self.shape[0]}"
            )
        if nb_i == 1:
            arr = read_zeta_vq_lr_q_slice(
                self.path, q0_i, mesh=self._mesh, meta=self._meta,
            )
        else:
            with SlabIO(self.path, mode="r", mesh=self._mesh) as io:
                arr = io.read_slab(
                    "zeta_vq_lr/zeta",
                    shape=(nb_i, self.mu_carrier, self.shape[2]),
                    dtype=self.dtype,
                    offset=(q0_i, 0, 0),
                    mesh=self._mesh,
                    partition_spec=sharding.spec,
                )
        return arr

    def __getitem__(self, idx):
        """Host diagnostic slice (used only by bounded ``run_gates`` / ``run_nulls``)."""
        sh = NamedSharding(self._mesh, P(None, ("x", "y"), None))
        if isinstance(idx, (int, np.integer)):
            q_i = int(idx)
            if q_i < 0:
                q_i += self.shape[0]
            return _to_host(self.read_q_slab(q_i, 1, sharding=sh))[0]
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            if step == 1:
                if stop <= start:
                    return np.zeros((0, self.mu_carrier, self.shape[2]), dtype=self.dtype)
                return _to_host(self.read_q_slab(start, stop - start, sharding=sh))
            rows = list(range(start, stop, step))
            if not rows:
                return np.zeros((0, self.mu_carrier, self.shape[2]), dtype=self.dtype)
            return np.concatenate(
                [_to_host(self.read_q_slab(r, 1, sharding=sh)) for r in rows],
                axis=0,
            )
        raise TypeError(f"_BundleZetaVqLrTiles unsupported index: {type(idx).__name__}")


def _read_restart_qirr_tables_local(restart_file: str, nk_full: int, *, mesh=None):
    """Read paired ``V_qmunu`` IBZ ``QirrTables`` from ``restart_file``, or ``None``."""
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from file_io.restart_bundle import _pack_qirr_tables, _unpack_qirr_tables

    def _read():
        if not os.path.isfile(restart_file):
            return None
        from symmetry_maps import dataset_q_storage, read_tables
        with open_h5_settled(restart_file, "r") as rf:
            if "V_qmunu" not in rf or dataset_q_storage(rf["V_qmunu"]) != "ibz":
                return None
            try:
                vtbl = read_tables(rf, "V_qmunu")
            except (KeyError, ValueError):
                return None
            if int(vtbl.n_q_full) == int(nk_full) and int(vtbl.n_q_ibz) < int(nk_full):
                return _pack_qirr_tables(vtbl)
        return None

    packed = rank0_read_payload(
        restart_file, stage="vq_interp.read_qirr_tables", read=_read, mesh=mesh,
    )
    return None if packed is None else _unpack_qirr_tables(packed)


def _read_restart_stamps_local(restart_file: str, *, mesh=None):
    """Read ``(centroids_charge_md5, wfn_fingerprint)`` stamps from ``restart_file``."""
    import json
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from file_io.qp_wfn import QP_STATE_SOURCE_DATASET

    def _read():
        if not os.path.isfile(restart_file):
            return None, None
        with open_h5_settled(restart_file, "r") as rf:
            raw_cm = rf.attrs.get("centroids_charge_md5")
            if raw_cm is None:
                cm = None
            elif isinstance(raw_cm, (bytes, np.bytes_)):
                cm = bytes(raw_cm).decode("utf-8", "replace").strip() or None
            else:
                cm = str(raw_cm).strip() or None
            rfp = None
            if QP_STATE_SOURCE_DATASET in rf:
                try:
                    raw = rf[QP_STATE_SOURCE_DATASET][()]
                    b = raw if isinstance(raw, bytes) else np.asarray(raw).tobytes()
                    obj = json.loads(b.decode("utf-8", "strict").rstrip("\x00"))
                    if isinstance(obj, dict):
                        rfp = obj.get("wfn_fingerprint")
                except Exception:  # noqa: BLE001
                    rfp = None
            return cm, rfp

    return rank0_read_payload(
        restart_file, stage="vq_interp.read_restart_stamps", read=_read, mesh=mesh,
    )


def _read_wfn_mf_header_for_vq(input_file: str | None, *, mesh=None) -> dict | None:
    """Read small ``mf_header`` crystal/grid/symmetry fields from deck ``WFN.h5`` on rank 0."""
    if not input_file:
        return None
    from file_io.commit_state import rank0_read_payload

    def _read():
        from .bse_window import _parse_wfn_path
        from file_io.mf_header import read_mf_header
        wfn_path = _parse_wfn_path(input_file)
        if not wfn_path or not os.path.isfile(wfn_path):
            return None
        mf = read_mf_header(wfn_path)
        blat = float(np.real(mf.blat))
        return {
            "bvec": np.ascontiguousarray(np.asarray(mf.bvec, dtype=np.float64) * blat),
            "adot": np.ascontiguousarray(np.asarray(mf.adot, dtype=np.float64)),
            "cell_volume": float(np.real(mf.cell_volume)),
            "fft_grid": tuple(int(v) for v in np.asarray(mf.fft_grid).reshape(-1)),
            "sym_matrices": np.ascontiguousarray(np.asarray(mf.sym_matrices, dtype=np.int64)),
            "ntran": int(mf.ntran),
            "ecutwfc": float(mf.ecutwfc),
            "ifmax": np.asarray(mf.ifmax, dtype=np.int64),
        }

    return rank0_read_payload(
        str(input_file), stage="vq_interp.read_wfn_mf_header", read=_read, mesh=mesh,
    )


def _resolve_embedded_centroid_lattice(
    meta_fit: dict,
    fft_grid: tuple[int, int, int] | None,
    input_file: str | None,
):
    """Resolve the lattice divisor for ``r_mu_fft_idx`` from embedded attrs or deck centroids."""
    attrs = meta_fit.get("r_mu_fft_idx_attrs") or {}
    lat = attrs.get("centroid_lattice")
    if isinstance(lat, (tuple, list)) and len(lat) == 3:
        return tuple(int(v) for v in lat)
    if isinstance(lat, str) and lat.strip():
        toks = lat.replace(",", " ").split()
        if len(toks) == 3 and all(t.lstrip("-").isdigit() for t in toks):
            return tuple(int(t) for t in toks)
    if input_file is not None and fft_grid is not None:
        from file_io.isdf_header import table_lattice
        from gw.gw_config import LorraxConfig
        cpath = LorraxConfig.from_input_file(input_file).paths.centroids_file
        if cpath and os.path.isfile(cpath):
            return table_lattice(cpath, fft_grid)
    return fft_grid


def _build_canonical_q_full(kgrid) -> np.ndarray:
    """BGW-wrapped C-order fractional q grid matching ``restart_bundle``."""
    kg_i = tuple(int(v) for v in kgrid)
    kg_f = np.asarray(kg_i, dtype=np.float64)
    idx_f = np.stack(
        np.unravel_index(np.arange(int(np.prod(kg_i))), kg_i), axis=-1
    ).astype(np.float64)
    return np.where(idx_f > kg_f[None, :] / 2.0, idx_f - kg_f[None, :], idx_f) / kg_f[None, :]


def _build_embedded_vq_payload(
    restart_file: str,
    *,
    meta_fit: dict,
    vq_lr_meta: dict | None,
    mesh: Mesh,
    log_fn,
    input_file: str | None,
    require_slab: bool,
    require_full_bz_zeta: bool,
    include_interactions: bool,
) -> dict:
    """Assemble ``zx`` directly from ``tmp/interactions.h5`` with ZERO ``zeta.h5`` on disk."""
    from file_io import read_coulomb_policy_from_h5
    from file_io.centroids import rows_to_frac
    from file_io.commit_state import rank0_read_payload
    from file_io.restart_bundle import read_coarse_interactions
    from file_io.wfn_basis import centroid_table_md5

    is_vq_lr = vq_lr_meta is not None
    zx: dict = {
        "restart_file": restart_file,
        "zeta_file": None,
        "zeta_source": ("bundle_vq_lr" if is_vq_lr else "bundle_refit_meta"),
        "zeta_fit_provenance": meta_fit.get("zeta_fit_provenance"),
    }
    zx.update(
        read_coarse_interactions(
            restart_file, input_file, mesh, include_interactions=include_interactions,
        )
    )
    zx["nk"], zx["nb"], zx["ns"], zx["n_mu"] = zx["psi"].shape
    n_mu_logical = int(zx["n_mu_logical"])

    rmu_attrs = meta_fit.get("r_mu_fft_idx_attrs") or {}
    fft_grid = rmu_attrs.get("fft_grid")
    if fft_grid is not None:
        fft_grid = tuple(int(v) for v in fft_grid)

    need_wfn_mf = (not is_vq_lr) or (fft_grid is None) or (meta_fit.get("sym_matrices") is None)
    wfn_mf = _read_wfn_mf_header_for_vq(input_file, mesh=mesh) if need_wfn_mf else None
    if fft_grid is None and wfn_mf is not None:
        fft_grid = tuple(int(v) for v in wfn_mf["fft_grid"])

    if is_vq_lr:
        if int(vq_lr_meta["n_rmu_logical"]) != n_mu_logical:
            raise ValueError(
                f"VQ restart zeta_vq_lr n_rmu_logical={int(vq_lr_meta['n_rmu_logical'])} "
                f"disagrees with bundle n_mu_logical={n_mu_logical}"
            )
        zx["bvec"] = np.ascontiguousarray(vq_lr_meta["bvec"], dtype=np.float64)
        zx["adot"] = np.ascontiguousarray(vq_lr_meta["adot"], dtype=np.float64)
        zx["celvol"] = float(vq_lr_meta["cell_volume"])
        zx["zeta_cutoff"] = float(
            vq_lr_meta["zeta_cutoff_ry"]
            if vq_lr_meta.get("zeta_cutoff_ry") is not None
            else (meta_fit.get("zeta_cutoff_ry") or 0.0)
        )
        zx["vq_lr_meta"] = dict(vq_lr_meta)
        zx["vq_lr_e_cut_fit"] = float(vq_lr_meta["e_cut_fit"])
        g_lr = np.ascontiguousarray(vq_lr_meta["gvec"], dtype=np.int64)
        nq_stored = int(vq_lr_meta["n_q"])
        ng_lr = int(vq_lr_meta["nG_lr"])
        zx["gvec_lr"] = g_lr
        zx["gvec"] = np.broadcast_to(g_lr[None, :, :], (nq_stored, 3, ng_lr))
        zx["ngk"] = np.full(nq_stored, ng_lr, dtype=int)
        zx["ngkmax"] = ng_lr
        zx["nq"] = nq_stored
        zx["ZG"] = _BundleZetaVqLrTiles(
            restart_file, vq_lr_meta, mu_carrier=int(zx["n_mu"]), mesh=mesh,
        )
    else:
        if wfn_mf is None:
            raise ValueError(
                f"read_vq_payload(refit): {restart_file} has no embedded zeta_vq_lr and "
                "requires input_file pointing to WFN.h5 for lattice/FFT metadata."
            )
        zx["bvec"] = np.ascontiguousarray(wfn_mf["bvec"], dtype=np.float64)
        zx["adot"] = np.ascontiguousarray(wfn_mf["adot"], dtype=np.float64)
        zx["celvol"] = float(wfn_mf["cell_volume"])
        zcut = meta_fit.get("zeta_cutoff_ry")
        if zcut is None:
            prov_d = meta_fit.get("zeta_fit_provenance") or {}
            zcut = prov_d.get("zeta_cutoff_ry", wfn_mf["ecutwfc"])
        zx["zeta_cutoff"] = float(zcut)
        zx["ZG"] = None
        zx["gvec"] = None
        zx["ngk"] = None
        zx["ngkmax"] = 0
        zx["nq"] = int(zx["nk"])

    if fft_grid is not None:
        zx["nx"], zx["ny"], zx["nz"] = (int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2]))
        zx["n_rtot"] = int(zx["nx"] * zx["ny"] * zx["nz"])
    else:
        zx["nx"] = zx["ny"] = zx["nz"] = zx["n_rtot"] = 0

    rmu_idx = meta_fit.get("r_mu_fft_idx")
    if rmu_idx is None:
        raise ValueError(
            f"read_vq_payload: {restart_file} carries no embedded r_mu_fft_idx dataset; "
            "provide zeta.h5 / zeta_q.h5 or regenerate the restart bundle."
        )
    rmu_idx = np.asarray(rmu_idx, dtype=int)
    if int(rmu_idx.shape[0]) != n_mu_logical:
        raise ValueError(
            f"VQ restart r_mu_fft_idx has {int(rmu_idx.shape[0])} rows; "
            f"expected n_mu_logical={n_mu_logical}"
        )
    lattice = _resolve_embedded_centroid_lattice(meta_fit, fft_grid, input_file)
    if lattice is None:
        raise ValueError(
            f"read_vq_payload: {restart_file} r_mu_fft_idx lacks centroid_lattice/fft_grid attrs "
            "and no WFN/centroids input_file was supplied."
        )
    stamped_c_md5, r_fp = _read_restart_stamps_local(restart_file, mesh=mesh)
    if stamped_c_md5 and fft_grid is not None:
        emb_md5 = centroid_table_md5(rmu_idx, lattice, fft_grid)
        if str(emb_md5) != str(stamped_c_md5):
            raise ValueError(
                f"GATE vq_zeta_centroids_mismatch: {restart_file} embedded r_mu_fft_idx md5="
                f"{emb_md5!r} disagrees with centroids_charge_md5={stamped_c_md5!r}."
            )
    prov_d = meta_fit.get("zeta_fit_provenance")
    z_fp = prov_d.get("wfn_fingerprint") if isinstance(prov_d, dict) else None
    if r_fp and z_fp and str(r_fp) != str(z_fp):
        raise ValueError(
            f"GATE vq_zeta_wfn_mismatch: {restart_file} zeta_fit_provenance wfn_fingerprint="
            f"{z_fp!r} disagrees with restart wfn_fingerprint={r_fp!r}."
        )
    rmu_idx_pad = np.pad(rmu_idx, ((0, int(zx["n_mu"]) - rmu_idx.shape[0]), (0, 0)))
    zx["rmu_frac"] = rows_to_frac(rmu_idx_pad, lattice)

    sym_mats = meta_fit.get("sym_matrices")
    if sym_mats is None and wfn_mf is not None:
        sym_mats = wfn_mf.get("sym_matrices")
    if sym_mats is not None:
        zx["sym_matrices"] = np.ascontiguousarray(sym_mats, dtype=np.int64)
        zx["ntran"] = int(zx["sym_matrices"].shape[0])

    if wfn_mf is not None and wfn_mf.get("ifmax") is not None and wfn_mf["ifmax"].size:
        zx["nv"] = int(wfn_mf["ifmax"].ravel()[0])

    qirr_tables = _read_restart_qirr_tables_local(restart_file, int(zx["nk"]), mesh=mesh)
    zx["qirr_tables"] = qirr_tables
    zx["q_storage"] = "ibz" if int(zx["nq"]) != int(zx["nk"]) else "full_bz"

    if is_vq_lr:
        if require_full_bz_zeta and int(zx["nq"]) != int(zx["nk"]):
            raise ValueError(
                f"vq_interp needs FULL-BZ zeta storage: embedded zeta_vq_lr has "
                f"nq={zx['nq']} but k-grid has nk={zx['nk']}."
            )
        qraw = np.ascontiguousarray(vq_lr_meta["q_frac"], dtype=np.float64)
        if int(zx["nq"]) != int(zx["nk"]):
            if qirr_tables is None:
                raise ValueError(
                    f"read_vq_payload: embedded IBZ zeta_vq_lr (nq={zx['nq']}, nk={zx['nk']}) "
                    "requires authenticated paired V_qmunu qirr_tables."
                )
            if int(qirr_tables.n_q_ibz) != int(zx["nq"]):
                raise ValueError(
                    f"read_vq_payload: embedded zeta_vq_lr nq={zx['nq']} != "
                    f"V_qmunu n_q_ibz={int(qirr_tables.n_q_ibz)}."
                )
            dq_irr = qraw - np.asarray(qirr_tables.q_irr_frac, dtype=np.float64)
            if dq_irr.size and float(np.max(np.abs(dq_irr - np.rint(dq_irr)))) > 1e-10:
                raise ValueError(
                    "read_vq_payload: embedded zeta_vq_lr q_frac disagrees with "
                    "V_qmunu qirr_tables.q_irr_frac."
                )
            log_fn(
                f"  [vq_interp] embedded IBZ zeta_vq_lr loaded from {os.path.basename(restart_file)}: "
                f"nq={zx['nq']}, full-BZ nk={zx['nk']}, nG_lr={zx['ngkmax']} "
                f"(n_sym_spatial={int(qirr_tables.n_sym_spatial)}; zero zeta.h5 I/O)."
            )
        else:
            log_fn(
                f"  [vq_interp] embedded full-BZ zeta_vq_lr loaded from {os.path.basename(restart_file)}: "
                f"nq={zx['nq']}, nG_lr={zx['ngkmax']} (zero zeta.h5 I/O)."
            )
        zx["qfr_raw"] = qraw
        zx["qfr"] = qraw
    else:
        qfull = _build_canonical_q_full(zx["kgrid"])
        zx["qfr_raw"] = qfull
        zx["qfr"] = qfull
        log_fn(
            f"  [vq_interp] embedded zeta fit metadata loaded from {os.path.basename(restart_file)} "
            f"(refit mode; nk={zx['nk']}, n_mu={n_mu_logical}; zero zeta.h5 I/O)."
        )

    kg = np.asarray(zx["kgrid"], dtype=int)
    zx["k_int"] = np.rint(zx["qfr_raw"] * kg[None, :]).astype(int) % kg[None, :]
    zx["k_lookup"] = {tuple(v): i for i, v in enumerate(zx["k_int"])}
    assert len(zx["k_lookup"]) == int(zx["nq"]), "duplicate k labels in embedded q list"

    if int(zx["nq"]) != int(zx["nk"]):
        qfull = _build_canonical_q_full(zx["kgrid"])
        if qirr_tables is not None:
            irr_a = np.asarray(qirr_tables.irr_idx_q, dtype=np.int64)
            sym_a = np.asarray(qirr_tables.sym_idx_q, dtype=np.int64)
            for p in range(int(zx["nq"])):
                hits = np.flatnonzero((irr_a == p) & (sym_a == 0))
                if hits.size == 1:
                    qfull[int(hits[0])] = zx["qfr"][p]
        zx["qfr_full"] = qfull
    else:
        zx["qfr_full"] = zx["qfr"]

    zx["policy"] = rank0_read_payload(
        restart_file, stage="vq_interp.read_coulomb_policy",
        read=lambda: read_coulomb_policy_from_h5(restart_file), mesh=mesh,
    )
    if require_slab:
        assert_slab_scope(zx["bvec"], qfr=zx["qfr"], policy=zx["policy"], source=restart_file)
    return zx


def read_vq_payload(
    restart_file: str,
    zeta_file: str | None = None,
    *,
    mesh: Mesh | None = None,
    log_fn=print,
    input_file=None,
    require_slab: bool = True,
    require_full_bz_zeta: bool = True,
    include_interactions: bool = True,
) -> dict:
    """Load the coarse-grid V(q) payload, preferring embedded ``interactions.h5`` data.

    1. **2D slab ``interp`` path**: when ``restart_file`` embeds ``zeta_vq_lr``
       (plus ``r_mu_fft_idx``), loads the low-G shell directly from
       ``restart_file`` without touching ``zeta.h5`` / ``zeta_q.h5``.
    2. **``refit`` path** (``include_interactions=False`` and
       ``require_slab=False``): when ``zeta_file`` is ``None`` or absent on disk
       and ``restart_file`` embeds ``r_mu_fft_idx`` + fit metadata, loads
       directly from ``restart_file`` + ``WFN.h5`` on both 2D slabs and 3D bulk
       crystals with zero ``zeta.h5`` on disk.
    3. **Pre-1.0 legacy fallback**: when ``restart_file`` lacks embedded
       ``zeta_vq_lr`` / fit metadata, resolves ``zeta_file`` (or sibling
       ``zeta.h5`` / ``zeta_q.h5`` via :func:`file_io.paths.resolve_zeta_path`)
       and delegates to ``file_io.restart_bundle.read_vq_payload``.
    """
    from common.collectives import resolve_mesh
    from file_io.commit_state import agreed_path_exists
    from file_io.paths import resolve_zeta_path
    from file_io.restart_bundle import (
        read_zeta_fit_metadata_from_bundle,
        read_zeta_vq_lr_meta,
    )

    mesh_use = resolve_mesh() if mesh is None else mesh
    z_arg = (str(zeta_file).strip() or None) if zeta_file is not None else None
    meta_fit = read_zeta_fit_metadata_from_bundle(restart_file, mesh=mesh_use)
    vq_lr_meta = read_zeta_vq_lr_meta(restart_file, mesh=mesh_use)

    if vq_lr_meta is not None and meta_fit.get("r_mu_fft_idx") is not None:
        return _build_embedded_vq_payload(
            restart_file,
            meta_fit=meta_fit,
            vq_lr_meta=vq_lr_meta,
            mesh=mesh_use,
            log_fn=log_fn,
            input_file=input_file,
            require_slab=require_slab,
            require_full_bz_zeta=require_full_bz_zeta,
            include_interactions=include_interactions,
        )

    has_disk_zeta = bool(
        z_arg and agreed_path_exists(z_arg, is_file=True, mesh=mesh_use)
    )
    if (
        (not include_interactions)
        and (not require_slab)
        and (not has_disk_zeta)
        and meta_fit.get("r_mu_fft_idx") is not None
    ):
        return _build_embedded_vq_payload(
            restart_file,
            meta_fit=meta_fit,
            vq_lr_meta=None,
            mesh=mesh_use,
            log_fn=log_fn,
            input_file=input_file,
            require_slab=False,
            require_full_bz_zeta=require_full_bz_zeta,
            include_interactions=False,
        )

    if z_arg is None:
        z_arg = resolve_zeta_path(os.path.dirname(os.path.abspath(restart_file)))
    zx = _legacy_read_vq_payload(
        restart_file,
        z_arg,
        mesh=mesh_use,
        log_fn=log_fn,
        input_file=input_file,
        require_slab=require_slab,
        require_full_bz_zeta=require_full_bz_zeta,
        include_interactions=include_interactions,
    )
    zx.setdefault("zeta_source", "zeta_file")
    return zx




# ===========================================================================
# SCOPE — is this deck a slab at all?
# ===========================================================================
def slab_scope_violations(bvec, qfr=None, policy=None) -> list[str]:
    """Every way this deck falls outside ``vq_interp``'s slab scope, in prose.

    Empty list = in scope.  Pure: plain arrays and the parsed Coulomb-policy
    dict in, strings out, no file handles — so the conditions are testable on
    cell geometry alone, which is how they are gated
    (``tests/test_bse_vq_interp_scope.py``).

    THE MODULE IS SLAB-ONLY IN TWO INDEPENDENT WAYS, and until 2026-08-10
    neither said so out loud.

    1. **The kernel is hardwired.**  :func:`v_slab_on_set` — every ``v`` in
       this module, the SR/LR split included — is the Ismail-Beigi 2-D
       truncation ``8π/K² · f2d / Ω`` with ``f2d = 1 − e^{−z_c|K_∥|}
       cos(K_z z_c)``, ``z_c = π/b3_z``.  There is no ``sys_dim`` anywhere in
       this file.  A deck with ``sys_dim = 3`` built its stored ``V_qmunu``
       from the BULK kernel (``vcoul.bulk_3d``, no ``f2d``), so the two are
       different operators and ``run_gates``' ``makeVq_vs_disk`` compares
       apples to oranges.  MEASURED on the ``si_bse_debug`` parent
       (``/pscratch/sd/j/jackm/xd_parent``, nq = 64, n_μ = 936): the slab
       kernel gives **3.218e-01** against a 5e-6 tolerance — the number
       ``PIPELINE_HEALTH.md`` punch row 23 opened with — and rebuilding the
       same tiles with the bulk kernel instead drops it to **4.593e-02**,
       with the remainder attributable to the deck's own
       ``mc_average_vcoul_body = true`` mini-BZ head-slot injection, which
       this module does not model either.  Neither number is evidence about
       the interpolation: ``makeVq_vs_disk`` is an ON-GRID check of the
       stored ζ against the stored tiles and runs before any fit.

    2. **The long-range model's channels only exist on a slab.**  Stage 2
       fits ``M_μ(K_x, K_y)`` once per ``|G_z|`` channel.  That is exact only
       when ``K_z`` is CONSTANT within a channel, which needs ``b3 ∥ z``,
       ``b1, b2 ⊥ z`` AND ``q_z = 0`` on the coarse grid — then
       ``K_z = G_z·|b3|`` identically.  On an fcc cell neither holds:
       ``si_bse_debug``'s ``b3 = 0.6123·(1, −1, 1)`` has in-plane components
       of exactly its own length, so ``run_gates``' ``slab_axes_offdiag``
       reads **1.000e+00** — not a small number that might be tightened away,
       but the ratio a cubic reciprocal lattice takes by construction.  The
       in-plane polynomial would be fitting a ``K_z`` it cannot see.

    So a bulk deck is not a tuning problem, and no change to the fit reaches
    it.  ``--vq-mode ongrid`` (exact at every Q on the BSE grid) and
    ``--vq-mode refit`` (the per-Q ζ refit) are the modes that serve one.

    ``policy`` is :func:`file_io.read_coulomb_policy_from_h5`'s dict, or
    ``None`` for a restart written before the stamp; an unstamped file is
    judged on geometry alone, which is the safe direction — condition 2 is
    the one that cannot be worked around, and it needs no stamp to see.
    """
    out = []
    bvec = np.asarray(bvec, dtype=np.float64)
    sys_dim = (policy or {}).get("sys_dim", "")
    if str(sys_dim).strip() not in ("", "2"):
        out.append(
            f"the restart's Coulomb-policy stamp says sys_dim={sys_dim}, but "
            f"this module builds every v(q+G) with the 2-D Ismail-Beigi slab "
            f"truncation (v_slab_on_set) and has no other kernel; the stored "
            f"V_qmunu was built with the sys_dim={sys_dim} kernel, so the two "
            f"are different operators")
    # ``b3_z`` is the denominator of ``run_gates``' ``slab_axes_offdiag`` AND
    # of the truncation length ``z_c = π/b3_z``; a cell with no z-projection
    # on b3 at all has neither, so it is named rather than divided by.
    b3z = abs(float(bvec[2, 2]))
    if b3z <= 1e-12 * float(np.max(np.abs(bvec))):
        out.append(
            f"b3 has no z-projection to speak of (|b3_z| = {b3z:.3e}), so the "
            f"slab truncation length z_c = π/b3_z is undefined and there is no "
            f"axis for the |G_z| channels to be channels of")
    else:
        offdiag = float(max(np.max(np.abs(bvec[2, :2])),
                            np.max(np.abs(bvec[:2, 2]))) / b3z)
        if offdiag > 1e-12:
            out.append(
                f"the cell's axes are not slab-separable: max|b3_xy|/|b3_z| "
                f"and max|b1_z, b2_z|/|b3_z| reach {offdiag:.3e} "
                f"(slab_axes_offdiag, tolerance 1e-12), so K_z is not constant "
                f"within a |G_z| channel and the per-channel in-plane fit has "
                f"an unmodelled variable")
    if qfr is not None:
        qz = float(np.max(np.abs(np.asarray(qfr, dtype=np.float64)[:, 2])))
        if qz > 1e-12:
            out.append(
                f"the coarse q-grid is not planar: max|q_z| = {qz:.3e}, so "
                f"K_z = q_z·b3_z + G_z·|b3| varies across the samples of one "
                f"|G_z| channel even on slab-separable axes")
    return out


def assert_slab_scope(bvec, qfr=None, policy=None, *, source="") -> None:
    """Refuse an out-of-scope deck by name.  See :func:`slab_scope_violations`.

    THE ONE SITE, and it is :func:`build_vq_evaluator` that calls it — the
    b26p MODEL build, which is the thing that is slab-only — still before
    anything expensive, so the refusal arrives instead of ``build_cq`` + a
    gate battery whose numbers are consequences rather than causes.  The
    refit caller loads ζ with ``require_slab=False`` and never reaches here.
    """
    why = slab_scope_violations(bvec, qfr=qfr, policy=policy)
    if not why:
        return
    where = f" ({source})" if source else ""
    raise ValueError(
        "vq_interp is a SLAB model and this deck is not a slab" + where
        + ".  " + "  ".join(f"({i + 1}) {w}." for i, w in enumerate(why))
        + "  None of these is a tuning problem and no change to the long-range "
          "fit reaches them.  On a bulk deck use `--vq-mode ongrid` (exact, "
          "but only at Q on the BSE grid) or `--vq-mode refit` (the per-Q "
          "zeta refit, exact at ANY Q: it takes the producer's own Coulomb "
          "entry point on a sys_dim=3 deck -- make_v_on_set -- and the driver refits "
          "every path Q behind an on-grid null).  See the module docstring's "
          "SCOPE note and PIPELINE_HEALTH.md punch row 23, which is this "
          "refusal's measured history.")


# ===========================================================================
# grid / sphere / kernel primitives (reference arithmetic verbatim)
# ===========================================================================
def flat_idx(zx, gv):
    """(3, n) int Miller → flat C-order FFT index."""
    return ((gv[0] % zx["nx"]) * zx["ny"] + gv[1] % zx["ny"]) * zx["nz"] \
        + gv[2] % zx["nz"]


def _diagnostic_host_bound(name, nbytes):
    """Refuse oversized legacy host diagnostics before their first allocation."""
    from runtime.tiles import TILE_BYTES
    if int(nbytes) > TILE_BYTES:
        raise ValueError(f'{name}: host diagnostic needs {int(nbytes)/1e9:.3f} GB; '
                         f'the fixed diagnostic limit is {TILE_BYTES/1e9:.3f} GB. '
                         'Use the sharded production calculation at this size.')


def _put_mu_tiles(tiles, shape, sharding):
    """Place independent host μ columns using only their addressable blocks."""
    def tile(index):
        mu = index[-1]
        key = (mu.start or 0, mu.stop or shape[-1])
        return tiles[key][index[:-1]]
    return device_put_process_tiles(shape, sharding, tile)


def _diagnostic_phase(zx, q, sign):
    """One bounded diagnostic phase, without retaining full real-space coordinates."""
    axes = [np.exp(sign*2j*np.pi*float(zx['qfr'][q, i])*
                   np.arange(int(zx[key]))/int(zx[key]))
            for i, key in enumerate(('nx', 'ny', 'nz'))]
    return (axes[0][:, None, None]*axes[1][None, :, None]*
            axes[2][None, None, :]).reshape(-1)


def recon(zx, q):
    """ζ_q(μ, r) in the lab frame on the full FFT grid (gates only)."""
    _diagnostic_host_bound('recon', 96*int(zx['n_mu'])*int(zx['n_rtot'])
        + 16*int(zx['n_mu'])*int(zx['ngkmax']) + 32*int(zx['n_rtot']))
    ZGq = zx["ZG"][q]
    box = np.zeros((zx["n_mu"], zx["n_rtot"]), dtype=np.complex128)
    fi = flat_idx(zx, zx["gvec"][q])
    n = int(zx["ngk"][q])
    box[:, fi[:n]] = ZGq[:, :n]
    R = np.fft.ifftn(box.reshape(zx["n_mu"], zx["nx"], zx["ny"], zx["nz"]),
                     axes=(1, 2, 3), norm="backward"
                     ).reshape(zx["n_mu"], zx["n_rtot"])
    return R * _diagnostic_phase(zx, q, +1)[None, :]


def to_sphere(zx, zr, q):
    """rows(r) → rows(G) on sphere(q), for bounded host diagnostics only."""
    _diagnostic_host_bound('to_sphere', 80*int(zr.shape[0])*int(zx['n_rtot'])
        + 16*int(zr.shape[0])*int(zx['ngkmax']) + 32*int(zx['n_rtot']))
    ph = _diagnostic_phase(zx, q, -1)
    box = np.fft.fftn((zr * ph[None, :]).reshape(-1, zx["nx"], zx["ny"],
                                                 zx["nz"]),
                      axes=(1, 2, 3), norm="backward"
                      ).reshape(zr.shape[0], zx["n_rtot"])
    fi = flat_idx(zx, zx["gvec"][q])
    n = int(zx["ngk"][q])
    out = np.zeros((zr.shape[0], zx["ngkmax"]), dtype=np.complex128)
    out[:, :n] = box[:, fi[:n]]
    return out


def v_slab_on_set(zx, qfrac, GS, kind="slab", alpha=None):
    """Slab-truncated Coulomb kernel on an explicit Miller set at momentum
    ``qfrac`` (wrapped fractional), per G channel, K = q+G Cartesian (1/bohr):
        v(K) = 8π / K² · f2d / V_cell,
        f2d  = 1 − exp(−z_c |K_∥|) cos(K_z z_c),   z_c = π / b3_z
    Only the true divergence K² < 1e-12 is zeroed (the q=0 G=0 slot);
    at q ≠ 0 the finite G=0 term is part of the body (measured: zeroing it
    moves makeVq-vs-disk from ~1e-9 to 0.33).  Split (stable expm1;
    vSR+vLR == v to 1e-13, gated):
        slab_lr: v · e^{−K²/4α²}      slab_sr: v · (−expm1(−K²/4α²))

    NOT DEDUPED INTO ``vcoul.Slab2D``, deliberately.  Same FORMULA, different
    ARITHMETIC: the service spells it ``v_reg * fact`` and is bit-compared
    against BGW's pre-port table, this spells it ``8π/K² · f2d / celvol``, and
    the two differ in the last ulp — not a free swap under a 5e-6
    ``makeVq_vs_disk`` gate.  The ``slab_sr``/``slab_lr`` split has no service
    equivalent on an explicit Miller set at all.  The refit's BULK kernel does
    go through the entry point (:func:`make_v_on_set`).
    """
    K = zx["bvec"].T @ (np.asarray(qfrac)[:, None] + GS.astype(np.float64))
    K2 = np.sum(K * K, axis=0)
    zero = K2 < 1e-12
    K2s = np.where(zero, 1.0, K2)
    zc = np.pi / zx["bvec"][2, 2]
    f2d = 1.0 - np.exp(-zc * np.sqrt(K[0] ** 2 + K[1] ** 2)) \
        * np.cos(K[2] * zc)
    v = 8.0 * np.pi / K2s * f2d / zx["celvol"]
    if kind == "slab_lr":
        v = v * np.exp(-K2 / (4.0 * alpha ** 2))
    elif kind == "slab_sr":
        v = v * (-np.expm1(-K2 / (4.0 * alpha ** 2)))
    return np.where(zero, 0.0, v)


def make_v_on_set(zx, policy, log_fn=log.debug, *, sys_dim=None):
    """The kernel the REFIT contracts with — the PRODUCER's, not this module's.

    ``v_slab_on_set`` above is the 2-D Ismail-Beigi truncation, and it is the
    only kernel the b26p long-range model can have, because that model's
    ``|G_z|`` channels only exist on a slab (see
    :func:`slab_scope_violations`).  The **refit** is a different animal: it
    fits ζ at the target Q from the htransform ψ and contracts it with
    ``v`` directly, with no fitted model anywhere in the path.

    ``policy`` is ``file_io.read_coulomb_policy_from_h5``'s dict.  An explicit
    dimensionality (``sys_dim = 2`` or ``3`` via ``policy["sys_dim"]`` or the
    ``sys_dim`` keyword) is REQUIRED — unstamped / empty ``sys_dim`` refuses
    rather than silently defaulting to the 2-D slab kernel (closes P0-13).
    """
    dim_str = str(
        sys_dim if sys_dim is not None else (policy or {}).get("sys_dim", "")
    ).strip()
    if dim_str == "":
        raise ValueError(
            "GATE vq_refit_sys_dim: got unstamped/empty sys_dim (policy is absent "
            "or omits sys_dim); want: explicit '2' or '3'; "
            "why: silently defaulting unstamped restarts to the 2D slab kernel "
            "corrupts 3D bulk crystals; "
            "fix: regenerate the restart bundle with coulomb_policy stamped or pass "
            "explicit sys_dim=2|3."
        )
    if dim_str in ("0", "1"):
        raise ValueError(
            f"GATE vq_refit_sys_dim: got: sys_dim={dim_str!r}; want: '2' or '3'; "
            "why: vq_interp refit only implements 2D slab and 3D bulk Coulomb kernels "
            "(silently routing 0D/1D into 2D slab truncation produces wrong physics); "
            "fix: use on-grid BSE or implement 0D/1D truncation in vq_interp.make_v_on_set"
        )
    if dim_str == "2":
        return lambda qfrac, GS, kind="slab", alpha=None: v_slab_on_set(
            zx, qfrac, GS, kind, alpha)
    if dim_str != "3":
        raise ValueError(
            f"GATE vq_refit_sys_dim: got: sys_dim={dim_str!r}; want: '2' or '3'; "
            "why: unrecognized dimensionality cannot be routed to a Coulomb kernel; "
            "fix: set sys_dim = 2 or 3 in the deck/restart policy"
        )

    from gw.compute_vcoul import compute_v_q_per_G
    from vcoul import build_v_head_miniBZ_fn_3d

    cutoff = (policy or {}).get("bare_coulomb_cutoff", None)
    cutoff = float(cutoff) if cutoff not in (None, "") else None
    mc = str((policy or {}).get("mc_average_vcoul_body", "")).strip().lower()
    head_fn = (build_v_head_miniBZ_fn_3d(
        np.asarray(zx["kgrid"], dtype=int), zx["bvec"], zx["celvol"])
        if mc in ("true", "1", "yes") else None)
    log_fn(f"  [refit] bulk kernel via the producer's own entry point: sys_dim=3, "
           f"bare_coulomb_cutoff={cutoff}, mini-BZ head slot="
           f"{head_fn is not None} (mc_average_vcoul_body={mc!r}).  The "
           f"on-grid null below is what certifies this pairing.")

    def _v(qfrac, GS, kind="slab", alpha=None):
        if kind != "slab":
            raise NotImplementedError(
                "the bulk refit kernel has no SR/LR Gaussian split — that "
                "split exists for the b26p long-range model, which is "
                "slab-only and is not on the refit path")
        v = compute_v_q_per_G(
            np.asarray(qfrac, dtype=np.float64)[None, :],
            np.asarray(GS, dtype=np.int32)[None, :, :],
            bvec=zx["bvec"], cell_volume=zx["celvol"], sys_dim=3,
            vcoul_cutoff_ry=cutoff, v_head_fn=head_fn)
        return np.real(np.asarray(v)[0])

    return _v


def v_sphere(zx, q, kind="slab", alpha=None):
    """Kernel on the stored sphere at coarse q.  Returns (v, n_G)."""
    n = int(zx["ngk"][q])
    v = v_slab_on_set(zx, zx["qfr"][q], zx["gvec"][q][:, :n], kind, alpha)
    return v, n


def v_sphere_padded(zx, kind="slab", alpha=None):
    """Kernel rows on every stored sphere, zero-padded to ``ngkmax``:
    (nq, ngkmax) with v = 0 beyond ngk[q].  The zero pad makes batched
    A = ZG·√v identical to the per-q truncated ``make_vq`` factor (pad
    channels multiply any stored junk columns to exact zeros)."""
    v_all = np.zeros((zx["nq"], zx["ngkmax"]))
    for q in range(zx["nq"]):
        v, n = v_sphere(zx, q, kind, alpha)
        v_all[q, :n] = v[:n]
    return v_all


@jax.jit
def _vq_relF_chunk(ZG_b, v_b, Vd_b):
    A = ZG_b * jnp.sqrt(v_b)[:, None, :]
    V = jnp.einsum("bmg,bng->bmn", jnp.conj(A), A)
    d = V - Vd_b
    num = jnp.linalg.norm(d.reshape(d.shape[0], -1), axis=1)
    den = jnp.linalg.norm(Vd_b.reshape(Vd_b.shape[0], -1), axis=1)
    return num / den


@partial(jax.jit, donate_argnums=(0,))
def _xhx_acc(G, psi_kq_c, psi_c):
    X = jnp.einsum("knsm,kMsm->knMm", jnp.conj(psi_kq_c), psi_c)
    Xf = X.reshape(-1, X.shape[-1])
    return G + jnp.conj(Xf).T @ Xf


@lru_cache(maxsize=None)
def _hermitize_face3_fn(mesh_xy):
    """Hermitize a 3-D ``P(None,'x','y')`` stack via point-to-point ``transpose_xy``."""
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))

    @partial(jax.jit, out_shardings=face3)
    def _herm(c):
        return 0.5 * (c + jnp.conj(transpose_xy(c, mesh_xy)))

    return _herm


@lru_cache(maxsize=None)
def _concat_axis0_fn(out_sharding):
    @partial(jax.jit, out_shardings=out_sharding)
    def _concat(*chunks):
        return jnp.concatenate(chunks, axis=0)

    return _concat


@lru_cache(maxsize=8)
def _vq_gchunk_first_fn():
    @jax.jit
    def _first(ZG_g, v_g):
        A = ZG_g * jnp.sqrt(v_g)[None, :]
        return jnp.einsum("mg,ng->mn", jnp.conj(A), A)

    return _first


@lru_cache(maxsize=8)
def _vq_gchunk_acc_fn():
    @partial(jax.jit, donate_argnums=(0,))
    def _acc(V_acc, ZG_g, v_g):
        A = ZG_g * jnp.sqrt(v_g)[None, :]
        return V_acc + jnp.einsum("mg,ng->mn", jnp.conj(A), A)

    return _acc


@lru_cache(maxsize=8)
def _vq_relF_from_v_fn():
    @jax.jit
    def _relf(V, Vd):
        return jnp.linalg.norm(V - Vd) / jnp.linalg.norm(Vd)

    return _relf


def _vq_relF_chunk_plan(nq: int, n_mu: int, n_g: int, *, cap_bytes: int | None = None) -> tuple[int, int]:
    """Return ``(q_chunk, g_chunk)`` bounded by ``TILE_BYTES`` for :func:`_batched_vq_relF`."""
    from runtime.tiles import TILE_BYTES, tile_units

    cap = int(TILE_BYTES if cap_bytes is None else cap_bytes)
    nq_i, n_mu_i, n_g_i = max(0, int(nq)), max(1, int(n_mu)), max(1, int(n_g))
    if nq_i == 0:
        return 1, n_g_i
    per_q = max(1, 16 * n_mu_i * n_g_i + 16 * n_mu_i * n_mu_i)
    qc = tile_units(per_q, nq_i, cap_bytes=cap)
    if 16 * n_mu_i * n_g_i > cap and n_g_i > 1:
        g_chunk = tile_units(max(1, 16 * n_mu_i), n_g_i, cap_bytes=cap)
        return 1, g_chunk
    return qc, n_g_i


def _batched_vq_relF(ZG, v_all, V_ref, q_chunk=None):
    """relF(make_vq(q), V_ref[q]) for every q — the per-q tile rebuild
    V = conj(A)A^T, A = ZG·√v, batched on device in budgeted q (and G) chunks
    sized via ``runtime.tiles.tile_units``."""
    nq = int(ZG.shape[0])
    if nq == 0:
        return np.empty((0,), dtype=np.float64)
    n_mu, n_g = int(ZG.shape[1]), int(ZG.shape[2])
    auto_qc, g_chunk = _vq_relF_chunk_plan(nq, n_mu, n_g)
    if g_chunk < n_g:
        first_fn = _vq_gchunk_first_fn()
        acc_fn = _vq_gchunk_acc_fn()
        relf_fn = _vq_relF_from_v_fn()
        res = np.empty((nq,), dtype=np.float64)
        for q in range(nq):
            V_acc = None
            for g0 in range(0, n_g, g_chunk):
                g1 = min(g0 + g_chunk, n_g)
                zg_sl = np.asarray(ZG[q, :, g0:g1])
                v_sl = np.asarray(v_all[q, g0:g1])
                pad_g = g_chunk - (g1 - g0)
                if pad_g > 0:
                    zg_sl = np.pad(zg_sl, ((0, 0), (0, pad_g)))
                    v_sl = np.pad(v_sl, (0, pad_g))
                zg_d, v_d = jnp.asarray(zg_sl), jnp.asarray(v_sl)
                V_acc = first_fn(zg_d, v_d) if V_acc is None else acc_fn(V_acc, zg_d, v_d)
            res[q] = float(jax.device_get(relf_fn(V_acc, jnp.asarray(V_ref[q]))))
        return res

    qc = auto_qc if q_chunk is None else max(1, min(nq, int(q_chunk)))
    out = []
    for q0 in range(0, nq, qc):
        q1 = min(q0 + qc, nq)
        n_act = q1 - q0
        zg_b = np.asarray(ZG[q0:q1])
        v_b = np.asarray(v_all[q0:q1])
        vr_b = np.asarray(V_ref[q0:q1])
        if qc > 1 and n_act < qc:
            pad_q = qc - n_act
            zg_b = np.pad(zg_b, ((0, pad_q), (0, 0), (0, 0)))
            v_b = np.pad(v_b, ((0, pad_q), (0, 0)))
            vr_b = np.pad(vr_b, ((0, pad_q), (0, 0), (0, 0)))
        vals = np.asarray(jax.device_get(_vq_relF_chunk(
            jnp.asarray(zg_b), jnp.asarray(v_b), jnp.asarray(vr_b))))
        out.append(vals[:n_act])
    return np.concatenate(out)


def build_cq_q_chunk(*, nq, nb, ns, n_mu, n_r, mesh_xy):
    """q rows per :func:`build_cq` pass, from the fixed tile.

    A pass holds the sharded accumulator P_R and its update (2·nR·ns²·n_μ²·16/P),
    then per q the replicated ψ row and its conjugate transpose (2·nb·ns·n_μ·16)
    and the face-sharded Pk row (ns²·n_μ²·16/P).  The q rows are the tiled part:
    the most whose bytes fit the fixed tile (``runtime.tiles``), at least 1 and
    at most nq, from the shapes alone.
    """
    from runtime.tiles import tile_units
    n_dev = int(mesh_xy.devices.size)
    face = 16.0 * int(ns) ** 2 * int(n_mu) ** 2 / n_dev
    per_q = 2.0 * 16.0 * int(nb) * int(ns) * int(n_mu) + face
    chunk = tile_units(per_q, int(nq))
    return chunk


def _coarse_device_psi(zx, mesh_xy):
    """Require the loader's canonical all-rank centroid carrier."""
    psi = zx['psi']
    expected = NamedSharding(mesh_xy, P(None, None, None, ('x', 'y')))
    if (not isinstance(psi, jax.Array) or psi.ndim != 4 or psi.dtype != jnp.complex128
            or psi.shape != (int(zx['nk']), int(zx['nb']), int(zx['ns']), int(zx['n_mu']))
            or not psi.sharding.is_equivalent_to(expected, 4)):
        raise ValueError('V(q) requires canonical device wavefunctions from read_vq_payload; '
                         'a replicated host wavefunction bank is not supported')
    return psi


def _uniform_qfr_grid_map(qfr: np.ndarray, kg: np.ndarray):
    """If ``qfr`` covers uniform ``kg = (nkx, nky, nkz)`` (modulo constant shift),
    return ``(perm_to_grid, flat_coord, q0, has_shift)``, else ``None``.

    ``perm_to_grid`` maps C-order grid slot ``u -> row`` in ``qfr``;
    ``flat_coord`` maps ``row -> u``.  Exact for any row ordering and any
    uniform shift ``q0``.
    """
    qfr_arr = np.asarray(qfr, dtype=np.float64)
    kg_i = np.asarray(kg, dtype=np.int64).reshape(3)
    nq = int(qfr_arr.shape[0])
    if nq != int(np.prod(kg_i)) or nq == 0:
        return None
    q0 = qfr_arr[0].copy()
    # Snap q0 to 0 when qfr is already unshifted (the standard q = k - k' case).
    if np.all(np.abs(q0 * kg_i - np.rint(q0 * kg_i)) < 1e-10):
        q0 = np.zeros(3, dtype=np.float64)
    scaled = (qfr_arr - q0[None, :]) * kg_i[None, :]
    rounded = np.rint(scaled)
    if float(np.max(np.abs(scaled - rounded))) > 1e-9:
        return None
    coords = np.mod(rounded.astype(np.int64), kg_i[None, :])
    flat_coord = (coords[:, 0] * (kg_i[1] * kg_i[2])
                  + coords[:, 1] * kg_i[2]
                  + coords[:, 2]).astype(np.int32)
    if np.unique(flat_coord).size != nq:
        return None
    perm_to_grid = np.empty(nq, dtype=np.int32)
    perm_to_grid[flat_coord] = np.arange(nq, dtype=np.int32)
    has_shift = bool(np.linalg.norm(q0) > 1e-12)
    return perm_to_grid, flat_coord, q0, has_shift


@lru_cache(maxsize=32)
def _build_cq_fft_kernel(
    mesh_xy: Mesh,
    kg_t: tuple[int, int, int],
    nk: int,
    nb: int,
    ns: int,
    n_mu: int,
    nq: int,
):
    """Cached O(Nk log Nk) FFT Gram kernel for :func:`build_cq`."""
    from common.fft_helpers import make_flat_k_fftn, make_flat_k_ifftn

    face3_out = _ns(mesh_xy, P(None, "x", "y"), (nq, n_mu, n_mu), "build_cq.C_q")
    face3_k = _ns(mesh_xy, P(None, "x", "y"), (nk, n_mu, n_mu), "build_cq.C_q_full")
    spec_5d = P(None, None, None, face3_k.spec[1], face3_k.spec[2])
    flat_ifftn = make_flat_k_ifftn(mesh_xy, kg_t, spec_5d, norm="backward")
    flat_fftn = make_flat_k_fftn(mesh_xy, kg_t, spec_5d, norm="backward")
    psi_x_sh = _ns(mesh_xy, P(None, None, face3_k.spec[1]), (nk, nb, n_mu), "build_cq.psi_x")
    psi_y_sh = _ns(mesh_xy, P(None, None, face3_k.spec[2]), (nk, nb, n_mu), "build_cq.psi_y")
    face3_real = _ns(mesh_xy, face3_k.spec, (nk, n_mu, n_mu), "build_cq.C_R")

    @partial(jax.jit, out_shardings=face3_out)
    def _cq_fft(psi_in, perm_in, coord_in, phase_in):
        psi_g = psi_in if perm_in is None else jnp.take(psi_in, perm_in, axis=0)
        c_r0 = jax.lax.with_sharding_constraint(
            jnp.zeros((nk, n_mu, n_mu), dtype=jnp.float64), face3_real)

        def _spin_pair(idx, c_r_acc):
            a = idx // ns
            b = idx % ns
            pa = jax.lax.with_sharding_constraint(
                psi_g[:, :, a, :], psi_x_sh)
            pb = jax.lax.with_sharding_constraint(
                psi_g[:, :, b, :], psi_y_sh)
            pk = jax.lax.with_sharding_constraint(
                jnp.einsum("knm,knr->kmr", jnp.conj(pa), pb, optimize=True),
                face3_k)
            p_r = flat_ifftn(pk) * float(nk)
            return jax.lax.with_sharding_constraint(
                c_r_acc + (p_r.real * p_r.real + p_r.imag * p_r.imag),
                face3_real)

        c_r = jax.lax.fori_loop(0, ns * ns, _spin_pair, c_r0)
        c_r_c = c_r.astype(jnp.complex128)
        if phase_in is not None:
            c_r_c = c_r_c * phase_in[:, None, None]
        c_q_grid = flat_fftn(
            jax.lax.with_sharding_constraint(c_r_c, face3_k)) * (1.0 / float(nk))
        return c_q_grid if coord_in is None else jnp.take(c_q_grid, coord_in, axis=0)

    return _cq_fft


@lru_cache(maxsize=32)
def _build_cq_dft_kernels(
    mesh_xy: Mesh,
    nR: int,
    n_mu: int,
    nq: int,
    nb: int,
    q_chunk: int,
):
    """Cached direct-DFT fallback kernels for :func:`build_cq`."""
    face3_out = _ns(mesh_xy, P(None, "x", "y"), (nq, n_mu, n_mu), "build_cq.C_q")
    face3_R = _ns(mesh_xy, P(None, "x", "y"), (nR, n_mu, n_mu), "build_cq.C_R")
    psi_x_sh = _ns(mesh_xy, P(None, None, face3_out.spec[1]), (q_chunk, nb, n_mu), "build_cq.psi_x")
    psi_y_sh = _ns(mesh_xy, P(None, None, face3_out.spec[2]), (q_chunk, nb, n_mu), "build_cq.psi_y")

    @partial(jax.jit, donate_argnums=(0,), out_shardings=face3_R)
    def _pr_ab_acc(p_r, psi_c, eqr_c, a_idx, b_idx):
        pa = jax.lax.with_sharding_constraint(psi_c[:, :, a_idx, :], psi_x_sh)
        pb = jax.lax.with_sharding_constraint(psi_c[:, :, b_idx, :], psi_y_sh)
        pk = jnp.einsum("knm,knr->kmr", jnp.conj(pa), pb, optimize=True)
        return p_r + jnp.einsum("kR,kmr->Rmr", eqr_c, pk)

    @partial(jax.jit, donate_argnums=(0,), out_shardings=face3_R)
    def _cr_acc(c_r_total, p_r):
        return c_r_total + (p_r.real * p_r.real + p_r.imag * p_r.imag)

    @partial(jax.jit, out_shardings=face3_out)
    def _cq_dft_final(c_r, eqr):
        return jnp.einsum("qr,rmv->qmv", jnp.conj(eqr) / nq, c_r.astype(jnp.complex128))

    return face3_R, _pr_ab_acc, _cr_acc, _cq_dft_final


def build_cq(zx, mesh_xy: Mesh, q_chunk=None):
    """C_q Gram rebuild from ψ at centroids in ``O(N_k log N_k · N_μ² / P)``.

    Exact algebraic identity via batched 3D FFT convolution (no ``O(N_k²)``
    dense ``EqR`` DFT GEMMs, and spinor-pair ``(a, b)`` streaming reduces
    peak ``P_R`` residency by ``n_s²`` = 4x relative to the 5-D tensor):
        Pk_{a,b}(k, μ, ν) = Σ_n conj(ψ_{k,n,a,μ}) ψ_{k,n,b,ν}
        P_R(R; a,b,μ,ν)   = N_k · IFFT_k(Pk_{a,b})[R]
        C_R(R, μ, ν)      = Σ_{a,b} |P_R(R; a,b,μ,ν)|²
        C_q(q, μ, ν)      = (1/N_k) · FFT_R(C_R)[q]

    Supports both full-BZ (``nq == nk``) and IBZ (``nq < nk``) stored ζ tables,
    arbitrary row ordering of ``zx['qfr']``, and arbitrary uniform grid shifts
    (falling back to the direct DFT only for non-uniform ``qfr``).
    Returns ``C_q`` sharded on the ``(μ, ν)`` face ``P(None, 'x', 'y')``.
    """
    nq = int(zx["nq"])
    nk, nb, ns, n_mu = int(zx.get("nk", nq)), int(zx["nb"]), int(zx["ns"]), int(zx["n_mu"])
    psi = _coarse_device_psi(zx, mesh_xy)
    kg = np.asarray(zx["kgrid"], dtype=np.int64)
    kg_t = (int(kg[0]), int(kg[1]), int(kg[2]))
    rep = NamedSharding(mesh_xy, P())

    qfr_for_grid = zx["qfr"] if nq == nk else zx.get("qfr_full")
    grid_map = (_uniform_qfr_grid_map(qfr_for_grid, kg)
                if qfr_for_grid is not None else None)
    if grid_map is None and nq < nk and nk == int(np.prod(kg)):
        # IBZ ζ with canonical C-order full-BZ psi.
        perm_to_grid = np.arange(nk, dtype=np.int32)
        k_int = np.rint(np.asarray(zx["qfr"], dtype=np.float64) * kg[None, :]).astype(np.int64) % kg[None, :]
        flat_coord = ((k_int[:, 0] * kg[1] + k_int[:, 1]) * kg[2] + k_int[:, 2]).astype(np.int32)
        grid_map = (perm_to_grid, flat_coord, np.zeros(3, dtype=np.float64), False)
    elif grid_map is not None and nq < nk:
        perm_to_grid, _, q0, has_shift = grid_map
        k_int = np.rint(np.asarray(zx["qfr"], dtype=np.float64) * kg[None, :]).astype(np.int64) % kg[None, :]
        flat_coord = ((k_int[:, 0] * kg[1] + k_int[:, 1]) * kg[2] + k_int[:, 2]).astype(np.int32)
        grid_map = (perm_to_grid, flat_coord, q0, has_shift)

    if grid_map is not None:
        perm_to_grid, flat_coord, q0, has_shift = grid_map
        is_c_order_psi = bool(np.array_equal(perm_to_grid, np.arange(nk, dtype=np.int32)))
        is_c_order_out = bool(nq == nk and np.array_equal(flat_coord, np.arange(nk, dtype=np.int32)))

        phase_q0 = None
        if has_shift:
            Rall = np.array([[rx, ry, rz] for rx in range(kg_t[0])
                             for ry in range(kg_t[1]) for rz in range(kg_t[2])],
                            dtype=np.int64)
            Rw = ((Rall + kg // 2) % kg) - (kg // 2)
            phase_q0 = device_put_process_local(
                np.exp(-2j * np.pi * (Rw @ q0)), rep)

        perm_dev = (None if is_c_order_psi else
                    device_put_process_local(perm_to_grid, rep))
        coord_dev = (None if is_c_order_out else
                     device_put_process_local(flat_coord, rep))

        cq_fft = _build_cq_fft_kernel(mesh_xy, kg_t, nk, nb, ns, n_mu, nq)
        return cq_fft(psi, perm_dev, coord_dev, phase_q0)

    # Fallback for non-uniform qfr: spinor-pair streamed direct DFT (4x smaller P_R).
    Rall = np.array([[rx, ry, rz] for rx in range(kg_t[0])
                     for ry in range(kg_t[1]) for rz in range(kg_t[2])])
    Rw = ((Rall + kg // 2) % kg) - (kg // 2)
    nR = len(Rw)
    if q_chunk is None:
        q_chunk = build_cq_q_chunk(nq=nq, nb=nb, ns=ns, n_mu=n_mu, n_r=nR,
                                   mesh_xy=mesh_xy)
    EqR_np = np.exp(2j * np.pi * (zx["qfr"] @ Rw.T))
    face3_R, _pr_ab_acc, _cr_acc, _cq_dft_final = _build_cq_dft_kernels(
        mesh_xy, nR, n_mu, nq, nb, int(q_chunk))

    c_r_total = jnp.zeros((nR, n_mu, n_mu), jnp.float64, device=face3_R)
    for a in range(ns):
        for b in range(ns):
            p_r = jnp.zeros((nR, n_mu, n_mu), jnp.complex128, device=face3_R)
            a_dev = device_put_process_local(np.int32(a), rep)
            b_dev = device_put_process_local(np.int32(b), rep)
            for q0 in range(0, nq, q_chunk):
                sl = slice(q0, min(q0 + q_chunk, nq))
                p_r = _pr_ab_acc(p_r, psi[sl],
                                 device_put_process_local(EqR_np[sl], rep),
                                 a_dev, b_dev)
            c_r_total = _cr_acc(c_r_total, p_r)
    return _cq_dft_final(c_r_total, device_put_process_local(EqR_np, rep))


def kq_index(zx, ki, qi):
    """Index of wrap(k − q) on the stored grid."""
    d = zx["k_int"][ki] - zx["k_int"][qi]
    return zx["k_lookup"][tuple(d % zx["kgrid"])]


# ===========================================================================
# gate battery (reference run_gates; every value printed; any FAIL stops)
# ===========================================================================
def run_gates(zx, C_q):
    _diagnostic_host_bound('run_gates',
        96*int(zx['n_mu'])*int(zx['n_rtot'])
        + 32*min(48, int(zx['nq']))*int(zx['n_mu'])*int(zx['ngkmax'])
        + 64*int(zx['nq'])*int(zx['n_mu'])**2)
    ok = True

    def log(k, v, tol=None):
        nonlocal ok
        flag = "" if tol is None else ("  OK" if v <= tol else "  ** FAIL **")
        if tol is not None and v > tol:
            ok = False
        _LOGGER.debug(f"    [gate] {k:<44s} {v:.3e}{flag}")

    _LOGGER.debug("  [gates] vq_interp coarse data:")
    is_bundle_vq_lr = (zx.get("zeta_source") == "bundle_vq_lr")
    n0 = int(zx["ngk"][0])
    if int(zx.get("nx", 0)) > 0 and int(zx.get("n_rtot", 0)) > 0:
        zt = to_sphere(zx, recon(zx, 0), 0)
        log("recon_roundtrip_sphere_Gamma",
            relF(zt[:, :n0], zx["ZG"][0][:, :n0]), 1e-13)
    k2max = max(np.max(np.sum((zx["bvec"].T @ (zx["qfr"][q][:, None]
                               + zx["gvec"][q][:, :int(zx["ngk"][q])]
                               .astype(np.float64))) ** 2, axis=0))
                for q in range(zx["nq"]))
    if float(zx.get("zeta_cutoff", 0.0)) > 0.0:
        log("sphere_max|q+G|^2_minus_cutoff", max(0.0, k2max - zx["zeta_cutoff"]),
            1e-9)
    if not is_bundle_vq_lr:
        vd_ref = zx["Vqmunu"]
        if int(zx["nq"]) < int(zx["nk"]) and int(vd_ref.shape[0]) == int(zx["nk"]):
            kg_g = np.asarray(zx["kgrid"], dtype=np.int64)
            ki_g = np.rint(zx["qfr"] * kg_g[None, :]).astype(np.int64) % kg_g[None, :]
            rows_g = (ki_g[:, 0] * kg_g[1] + ki_g[:, 1]) * kg_g[2] + ki_g[:, 2]
            vd_ref = vd_ref[rows_g]
        vd = _batched_vq_relF(zx["ZG"], v_sphere_padded(zx), vd_ref)
        log("makeVq_vs_disk_Vqmunu_allq_max", float(np.max(vd)), 5e-6)
    else:
        _LOGGER.debug(
            "    [gate] makeVq_vs_disk_Vqmunu_allq_max            "
            "skipped (embedded low-G zeta_vq_lr shell; exact V_qmunu used directly)"
        )
    # X^H X == C_q (torus convention) at q=0 — device Gram, k-CHUNK
    # accumulated (the host loop + serial-BLAS zgemm cost 13.7 s at 12×12;
    # the un-chunked X tensor would be nk·nb²·n_μ·16 B ≈ 14.7 GB at the
    # nb=80 fit window — never materialized)
    q = 0
    kqs = (np.arange(zx["nk"]) if int(zx["nq"]) < int(zx["nk"])
           else np.array([kq_index(zx, k, q) for k in range(zx["nk"])]))

    G = jnp.zeros((zx["n_mu"], zx["n_mu"]), dtype=jnp.complex128)
    for k0 in range(0, zx["nk"], 16):
        sl = slice(k0, min(k0 + 16, zx["nk"]))
        G = _xhx_acc(G, jnp.asarray(zx["psi"][kqs[sl]]),
                     jnp.asarray(zx["psi"][sl]))
    # C_q is now a device array sharded on the (μ, ν) face; gather ONLY the
    # q=0 slice for this diagnostic (n_μ²·16 B, replicated) — the full stack is
    # never brought to host.
    C_q0 = _to_host(C_q[0]) if isinstance(C_q, jax.Array) else C_q[0]
    log("XHX_vs_Cq_torus_q0",
        relF(np.asarray(jax.device_get(G)), C_q0), 1e-8)
    for q in range(min(2, int(zx["nq"]))):
        v, n = v_sphere(zx, q)
        vs, _ = v_sphere(zx, q, kind="slab_sr", alpha=0.63)
        vl, _ = v_sphere(zx, q, kind="slab_lr", alpha=0.63)
        log(f"vSR+vLR==v_q{q}",
            float(np.max(np.abs(vs[:n] + vl[:n] - v[:n]))
                  / max(np.max(np.abs(v[:n])), 1e-300)), 1e-13)
    # Slab-axis separability (per-G_z channels need b3 ∥ z, b1/b2 in-plane).
    # BELT AND BRACES, not the guard: ``build_vq_evaluator`` has already
    # refused a non-slab cell by name (:func:`assert_slab_scope`) before this
    # battery runs, so on any deck that reaches here the line reads 0.000e+00.
    # It stays because a battery that prints every quantity it depends on is
    # how the row-23 attribution was possible at all.  Do NOT read a FAIL here
    # as an interpolation defect: it is cell geometry, and so is the
    # ``makeVq_vs_disk`` residual that accompanies it on a bulk deck (both
    # measured in :func:`slab_scope_violations`).
    bv = zx["bvec"]
    log("slab_axes_offdiag", float(max(np.max(np.abs(bv[2, :2])),
                                       np.max(np.abs(bv[:2, 2])))
                                   / np.abs(bv[2, 2])), 1e-12)
    assert ok, "vq_interp gate battery FAILED — stop (KNOWN_SANDBOX_ERRORS rule)"


# ===========================================================================
# STAGE 1 — offline preparation at the coarse grid points
# ===========================================================================
def lr_fit_degrees(zx, *, e_cut=None, shell_floor=FIT_SHELL_FLOOR):
    """THE CRITERION: which ``|G_z|`` channels the long-range model fits, and
    at what in-plane polynomial degree.  Returns ``{|G_z|: degree}``.  This is
    the ONE site that decides the fitted channel set; everything else
    (:func:`lr_gset`'s trim, :func:`lr_design_blocks`, the mini-BZ head-slot
    guard) reads the dict this returns, so they cannot drift apart.

        fit channel n  iff  (n·|b₃|)² ≤ E_eff,
        E_eff = max(e_cut, (shell_floor·|b₃|)²·(1 + FIT_FLOOR_MARGIN))

    **An energy cutoff, with a hard two-shell floor.**  That shape is the
    owner's ruling of 2026-08-10 — ``docs/architecture/decisions.md``, "The
    long-range channel criterion is an energy cutoff with a two-shell floor",
    which is the entry to cite; this docstring does not mint it — and both
    halves of it are load-bearing.

    *Why an energy cutoff.*  What this replaces was a hardcoded ``|G_z| ≤ 3``
    read off ``DEG_B26P``'s keys — a fixed shell COUNT spanning a
    cell-dependent energy window.  ``|b₃| = 2π/c`` shrinks as a slab's vacuum
    padding grows, so three shells cover 0.69 Ry on the MoS2 reference cell but
    only 0.077 Ry once the vacuum is tripled, while the LR superset's own
    (isotropic, 6.63 Ry) cutoff keeps widening.  Stage 1 subtracts the
    FULL-sphere ``V_LR`` and stage 3 adds back only the FITTED channels, so
    every unfitted channel is weight that is subtracted and never returned:
    measured **17.93 % of the long-range weight lost at 3× vacuum**, silently,
    because ``run_nulls`` tests the sampled ``Fch`` rather than the fitted
    model.  Tying the shell count to an ENERGY makes it follow ``1/|b₃|``
    instead of standing still, which is what closes that gap.

    *Why the floor, in the owner's own terms.*  The requirement is that the fit
    "reliably capture the first at least 2 G shells, because we need to capture
    G=0, which rolls by an umklapp vector at BZ boundaries."  The head slot is
    ``G* = argmin_G |Q+G|``, and at a zone boundary that argmin is NOT ``G=0``:
    it rolls onto a neighbouring reciprocal-lattice vector.  Past the boundary
    along z (``q_z = 0.6``) the argmin lands on ``G = [0,0,-1]``, i.e. the
    ``|G_z| = 1`` channel.  A criterion that captured only the literal first
    shell would leave that channel unfitted, its form factor identically zero,
    and the head magnitude would be multiplied by zero and dropped in silence.
    The floor is what makes the criterion incapable of that, whatever ``e_cut``
    or whatever cell it is handed.

    Two shells rather than one is also what the bulk control demands, and the
    two constraints agree: on Si (``|b₃| = 1.06``, where a 1 Ry cutoff alone
    would keep only ``|G_z| = 0``) the LR weight lost is **48.4 % at a
    zero-shell floor, 1.37 % at one shell, and 0.000 % at two** — two shells is
    the smallest floor that leaves a bulk cell bit-identical to today, and a
    third shell buys nothing there because the superset itself stops at
    ``|G_z| = 2``.  ``FIT_FLOOR_MARGIN`` only lifts the comparison off exact
    floating-point equality at ``|n| = shell_floor``.

    Worth knowing which half is carrying the guarantee where: on a THICK SLAB
    ``|b₃|`` is small, so the cutoff alone already reaches well past the rolled
    channel and the floor never binds.  It is on BULK and thin cells — large
    ``|b₃|``, few shells inside any reasonable energy — that the cutoff would
    strand the roll and the floor is the whole of the protection.  The floor
    costs nothing where it does not bind, which is why it is unconditional
    rather than a regime test.

    *The default, and why it is 1.0 Ry and not the 0.5 Ry sketch.*  The default
    has to sit in ``[0.691, 1.229) Ry`` to reproduce today's channel set
    exactly on the MoS2 reference deck — those bounds are ``(3|b₃|)²`` and
    ``(4|b₃|)²`` there — and it has to hold the 3×-vacuum loss under 1 %.
    **0.5 Ry fails both**: it drops the ``|G_z| = 3`` channel on the reference
    deck (161 → 115 columns, and the reference deck's own loss RISES 0.24 % →
    1.90 %), and it still leaves 2.04 % lost at 3× vacuum.  ``E_CUT_FIT = 1.0``
    is a round value mid-window, bit-identical on both reference decks, and
    measured (7×7 in-plane q sample, the metric of FIX_vq_interp.md §B.3):

        cell              fitted   nG    LR weight lost
        Si bulk           ≤2       123   0.000 %  (floor-dominated; today 0.00 %)
        MoS2 reference    ≤3       161   0.240 %  (today 0.24 % — identical set)
        MoS2 vacuum ×1.5  ≤5       253   0.189 %  (today 2.61 %)
        MoS2 vacuum ×2    ≤7       345   0.164 %  (today 7.17 %)
        MoS2 vacuum ×3    ≤10      483   0.290 %  (today 17.93 %)

    The extra channels enter at degree 0 — one complex coefficient each — so
    stage 2's solve is unchanged in practice; the cost is nG in the stage-3
    GEMM and in the host ``Fch`` block, and it is paid only in the regime that
    needs it (nothing on Si, nothing on the reference slab).
    """
    e_cut = E_CUT_FIT if e_cut is None else float(e_cut)
    if not e_cut > 0.0:
        raise ValueError(f"vq_interp fit cutoff must be positive, got {e_cut}")
    b3 = float(np.linalg.norm(np.asarray(zx["bvec"], dtype=np.float64)[2]))
    e_eff = max(e_cut, (int(shell_floor) * b3) ** 2 * (1.0 + FIT_FLOOR_MARGIN))
    nmax = int(np.floor(np.sqrt(e_eff) / b3))
    return {n: DEG_B26P.get(n, 0) for n in range(nmax + 1)}


def lr_gset(zx, alpha=ALPHA):
    """Fixed global Miller superset of the LR channel: all G with
    min_{q∈BZ, q_z=0} |q+G|² ≤ 4α² ln(1/ε_LR), minimised over a 13×13
    in-plane q sample (reference ``lr_gset``, verbatim).

    Every G_z channel stays in the set, including those the b26p model does
    not fit (their columns of ``M`` are exact zeros in ``eval_vq``):
    :func:`run_nulls`' ``F_own_rebuild_vs_cleaned_LR_tile_max`` null rebuilds
    the LR tile from the sampled ``Fch`` on this set and certifies its
    COVERAGE, which a G_z trim broke (5.793e-03 against 1e-6 on the MoS2 3×3
    deck; see FIX_vq_interp.md).
    """
    K2max = 4.0 * alpha ** 2 * np.log(1.0 / EPS_LR)
    Kmax = np.sqrt(K2max)
    nmax = [int(np.ceil(Kmax / np.linalg.norm(zx["bvec"][i]))) + 1
            for i in range(3)]
    gr = [np.arange(-n, n + 1) for n in nmax]
    GX, GY, GZ = np.meshgrid(*gr, indexing="ij")
    Gall = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], 0)
    ts = np.linspace(-0.5, 0.5, 13, endpoint=False)
    m = np.full(Gall.shape[1], np.inf)
    for tx in ts:
        for ty in ts:
            qf = np.array([tx, ty, 0.0])
            K = zx["bvec"].T @ (qf[:, None] + Gall.astype(np.float64))
            m = np.minimum(m, np.sum(K * K, axis=0))
    keep = m <= K2max
    return np.ascontiguousarray(Gall[:, keep])


def _sphere_slot(zx, q, GS):
    """Miller columns of GS → stored sphere slots at q; −1 where outside
    the sphere (channel is zero in the stored representation; Gaussian
    weight bounded by exp(−cutoff/4α²))."""
    n = int(zx["ngk"][q])
    lut = {tuple(g): i for i, g in enumerate(zx["gvec"][q][:, :n].T)}
    return np.array([lut.get(tuple(g), -1) for g in GS.T])


def _to_host(x):
    """Gather a device array to a full host numpy array on EVERY process,
    whether it is PROCESS-SPANNING or fully addressable.

    ONE line of delegation to :func:`common.collectives.gather_to_host`, which
    owns the three-arm branch (``device_get`` when fully addressable, a local
    shard read when merely replicated, ``process_allgather(tiled=True)`` when
    the shards are genuinely remote) and the incidents behind it.  The wrapper
    is not free-standing: ``tests/test_bse_gather_and_mesh.py`` ratchets it,
    and its four siblings, to REACH that service rather than re-derive it.

    WHAT MAKES IT LOAD-BEARING HERE: the collective arm is reached in a LOOP.
    ``prepare_coarse``'s ζ-clean tiles are q-sharded ``P(('x','y'),...)``
    across the whole mesh, so on a 16-process run every chunk takes it, and
    the ranks stay in lockstep only because that loop is deterministic (same
    nq / q_chunk on every process).
    """
    from common.collectives import gather_to_host
    return gather_to_host(x)


@lru_cache(maxsize=8)
def _unfold_fch_select_fn(mesh_xy: Mesh):
    """Select parent rows, target G-slots, and apply TRS conjugation on ``P(None, ('x','y'), None)``."""
    in_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh_xy, P())

    def _op(f_irr, irr_b, slot_b, trs_b):
        f_sel = jnp.take(f_irr, irr_b, axis=0)
        f_g = jnp.take_along_axis(f_sel, slot_b[:, None, :], axis=2)
        return jnp.where(trs_b[:, None, None], jnp.conj(f_g), f_g)

    return jax.jit(_op, in_shardings=(in_sh, rep, rep, rep), out_shardings=in_sh)


@lru_cache(maxsize=8)
def _take_axis0_sharded_fn(mesh_xy: Mesh, spec):
    """Cached JIT ``jnp.take(x, idx, axis=0)`` preserving ``spec``."""
    sh = NamedSharding(mesh_xy, spec)
    rep = NamedSharding(mesh_xy, P())

    def _op(x, idx):
        return jnp.take(x, idx, axis=0)

    return jax.jit(_op, in_shardings=(sh, rep), out_shardings=sh)


@lru_cache(maxsize=8)
def _stack_xy_faces_fn(mesh_xy: Mesh):
    """Cached JIT stack of ``P('x', 'y')`` tiles onto ``P(None, 'x', 'y')``."""
    out_sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _op(rows):
        return jnp.stack(rows, axis=0)

    return jax.jit(_op, out_shardings=out_sh)


@lru_cache(maxsize=8)
def _unstack_xy_row_fn(mesh_xy: Mesh):
    """Cached JIT row slice ``x[i]`` from ``P(None, 'x', 'y')`` onto ``P('x', 'y')``."""
    in_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    out_sh = NamedSharding(mesh_xy, P("x", "y"))
    rep = NamedSharding(mesh_xy, P())

    def _op(x, idx):
        return x[idx]

    return jax.jit(_op, in_shardings=(in_sh, rep), out_shardings=out_sh)


def _prepare_ibz_plan(zx, GS):
    """Build exact IBZ -> full-BZ unfold plan for ``prepare_coarse``, or ``None``.

    Because ``F_μ(q; G) = exp(+2πi (q+G)·r_μ) (S_q ζ̃)_μ(q+G)`` is centroid-centered,
    under any crystal space-group op ``{S | τ}`` (even nonsymmorphic) both the
    translation phase ``exp(-i (S K_p)·τ)`` and lattice-wrap phase ``exp(-2πi q_p·L_μ)``
    cancel identically, leaving:
        F[q, μ, G] = C_s( F[p, α_s(μ), G_p] ),   q_p + G_p = S_s^{-1}(q + G).
    And ``V_SRc`` transforms directly via ``symmetry_maps.unfold_isdf_operator(..., trs_rule='conj')``.
    """
    nq_stored = int(zx["nq"])
    nk_full = int(zx.get("nk", nq_stored))
    is_ibz_zeta = nq_stored < nk_full
    tables = zx.get("qirr_tables")
    sym_matrices = zx.get("sym_matrices")
    if tables is None or sym_matrices is None:
        if is_ibz_zeta:
            raise ValueError(
                "prepare_coarse: IBZ zeta_q.h5 requires authenticated paired V "
                "qirr_tables and mf_header sym_matrices.")
        return None
    n_sp = int(tables.n_sym_spatial)
    sym_mats = np.asarray(sym_matrices, dtype=np.int64)
    if sym_mats.ndim != 3 or sym_mats.shape[0] < n_sp or sym_mats.shape[1:] != (3, 3):
        if is_ibz_zeta:
            raise ValueError(
                f"prepare_coarse: sym_matrices shape {sym_mats.shape} cannot serve "
                f"n_sym_spatial={n_sp}.")
        return None
    irr_idx = np.asarray(tables.irr_idx_q, dtype=np.int32)
    sym_idx = np.asarray(tables.sym_idx_q, dtype=np.int32)
    q_irr_tbl = np.asarray(tables.q_irr_frac, dtype=np.float64)
    nq_irr = int(q_irr_tbl.shape[0])
    nq_full = int(irr_idx.shape[0])
    if nq_full != nk_full or nq_irr >= nq_full:
        return None

    S_sp = sym_mats[:n_sp].transpose(0, 2, 1)
    S_all = np.concatenate([S_sp, -S_sp], axis=0)
    S_all_inv = np.rint(np.linalg.inv(S_all.astype(np.float64))).astype(np.int64)
    eye3 = np.eye(3, dtype=np.int64)
    if not np.all(np.einsum("sij,sjk->sik", S_all, S_all_inv) == eye3[None]):
        if is_ibz_zeta:
            raise ValueError("prepare_coarse: non-unimodular symmetry matrix in zeta_q.h5")
        return None

    kg = np.asarray(zx["kgrid"], dtype=np.int64)
    if is_ibz_zeta:
        if nq_stored != nq_irr:
            raise ValueError(
                f"prepare_coarse: IBZ zeta nq={nq_stored} != qirr_tables n_q_irr={nq_irr}")
        parent_src_rows = np.arange(nq_irr, dtype=np.int32)
        q_irr_use = np.asarray(zx["qfr"], dtype=np.float64)
    else:
        parent_src_rows = np.empty(nq_irr, dtype=np.int32)
        for p in range(nq_irr):
            ki = tuple(int(v) for v in (np.rint(q_irr_tbl[p] * kg).astype(np.int64) % kg))
            if ki not in zx["k_lookup"]:
                return None
            parent_src_rows[p] = int(zx["k_lookup"][ki])
        q_irr_use = np.asarray(zx["qfr"], dtype=np.float64)[parent_src_rows]

    qfr_full = np.asarray(zx.get("qfr_full", zx["qfr"]), dtype=np.float64)
    if qfr_full.shape != (nq_full, 3):
        if is_ibz_zeta:
            raise ValueError(f"prepare_coarse: qfr_full shape {qfr_full.shape} != ({nq_full}, 3)")
        return None

    # Verify S_all[s] @ q_irr[p] == qfr_full[q] (mod Z^3) and build exact G_p lookup
    # via vectorized integer-key packing + np.searchsorted (bit-identical first-seen order).
    nG = int(GS.shape[1])
    GS_i64 = np.asarray(GS, dtype=np.int64)
    GS_f = GS_i64.astype(np.float64)
    bad_s = np.flatnonzero((sym_idx < 0) | (sym_idx >= S_all.shape[0]))
    if bad_s.size:
        q0 = int(bad_s[0])
        if is_ibz_zeta:
            raise ValueError(f"prepare_coarse: sym_idx[{q0}]={int(sym_idx[q0])} out of range")
        return None
    diff_all = np.einsum("qij,qj->qi", S_all[sym_idx], q_irr_use[irr_idx]) - qfr_full
    diff_err = np.max(np.abs(diff_all - np.rint(diff_all)), axis=1)
    bad_d = np.flatnonzero(diff_err > 1e-10)
    if bad_d.size:
        q0 = int(bad_d[0])
        if is_ibz_zeta:
            raise ValueError(
                f"prepare_coarse: symmetry map mismatch at full q={q0} "
                f"(p={int(irr_idx[q0])}, s={int(sym_idx[q0])}, diff={diff_all[q0].tolist()}).")
        return None
    SG_all = np.einsum("sij,jg->sig", S_all_inv, GS_f)  # (n_sym, 3, nG)
    q_shift = np.einsum("qij,qj->qi", S_all_inv[sym_idx], qfr_full) - q_irr_use[irr_idx]  # (nq_full, 3)
    Gp_f_all = SG_all[sym_idx] + q_shift[:, :, None]  # (nq_full, 3, nG)
    Gp_all = np.rint(Gp_f_all).astype(np.int64)
    non_int = np.flatnonzero(np.max(np.abs(Gp_f_all - Gp_all), axis=(1, 2)) > 1e-10)
    if non_int.size:
        if is_ibz_zeta:
            raise ValueError(f"prepare_coarse: non-integer G_p at q={int(non_int[0])}")
        return None

    # Pack 3-integer Miller keys into int64 (safe whenever span product < 2^62) and
    # resolve slots via np.searchsorted while preserving exact first-seen extension order.
    if nq_full == 0 or nG == 0:
        slot_map = np.empty((nq_full, nG), dtype=np.int32)
        GS_ext = np.ascontiguousarray(GS_i64, dtype=np.int64)
    else:
        gp_flat = np.ascontiguousarray(np.transpose(Gp_all, (0, 2, 1))).reshape(-1, 3)  # (nq_full*nG, 3)
        gs_t = np.ascontiguousarray(GS_i64.T)  # (nG, 3)
        mins = np.minimum(gs_t.min(axis=0), gp_flat.min(axis=0))
        maxs = np.maximum(gs_t.max(axis=0), gp_flat.max(axis=0))
        spans = (maxs - mins + 1).astype(np.int64)
        can_pack = (
            int(spans[0]) > 0 and int(spans[1]) > 0 and int(spans[2]) > 0
            and int(spans[0]) * int(spans[1]) * int(spans[2]) < (1 << 62)
        )
        if can_pack:
            s1, s2 = int(spans[1]), int(spans[2])
            gs_keys = ((gs_t[:, 0] - mins[0]) * s1 + (gs_t[:, 1] - mins[1])) * s2 + (gs_t[:, 2] - mins[2])
            gp_keys = ((gp_flat[:, 0] - mins[0]) * s1 + (gp_flat[:, 1] - mins[1])) * s2 + (gp_flat[:, 2] - mins[2])
            order_gs = np.argsort(gs_keys, kind="stable")
            sorted_gs = gs_keys[order_gs]
            pos = np.searchsorted(sorted_gs, gp_keys)
            in_gs = (pos < nG) & (sorted_gs[np.minimum(pos, nG - 1)] == gp_keys)
            slot_flat = np.empty(gp_keys.size, dtype=np.int32)
            slot_flat[in_gs] = order_gs[pos[in_gs]].astype(np.int32)
            miss_idx = np.flatnonzero(~in_gs)
            if miss_idx.size:
                miss_keys = gp_keys[miss_idx]
                _, first_pos, inv = np.unique(miss_keys, return_index=True, return_inverse=True)
                first_order = np.argsort(first_pos, kind="stable")
                rank_of_uniq = np.empty(first_order.size, dtype=np.int32)
                rank_of_uniq[first_order] = np.arange(first_order.size, dtype=np.int32)
                slot_flat[miss_idx] = np.int32(nG) + rank_of_uniq[inv]
                new_G = gp_flat[miss_idx[first_pos[first_order]]].T
                GS_ext = np.ascontiguousarray(np.concatenate([GS_i64, new_G], axis=1), dtype=np.int64)
            else:
                GS_ext = np.ascontiguousarray(GS_i64, dtype=np.int64)
            slot_map = slot_flat.reshape(nq_full, nG)
        else:
            # Overflow-safe fallback for extreme synthetic Miller spans (>= 2^62).
            g_lut = {tuple(int(x) for x in GS_i64[:, g]): g for g in range(nG)}
            g_list = [GS_i64[:, g] for g in range(nG)]
            slot_flat = np.empty(gp_flat.shape[0], dtype=np.int32)
            for idx_flat, row in enumerate(gp_flat):
                gt = (int(row[0]), int(row[1]), int(row[2]))
                idx_g = g_lut.get(gt)
                if idx_g is None:
                    idx_g = len(g_list)
                    g_lut[gt] = idx_g
                    g_list.append(row)
                slot_flat[idx_flat] = idx_g
            slot_map = slot_flat.reshape(nq_full, nG)
            GS_ext = np.ascontiguousarray(np.stack(g_list, axis=1), dtype=np.int64)
    parent_full_rows = np.empty(nq_irr, dtype=np.int32)
    for p in range(nq_irr):
        hits = np.flatnonzero((irr_idx == p) & (sym_idx == 0))
        if hits.size != 1:
            if is_ibz_zeta:
                raise ValueError(f"prepare_coarse: parent {p} missing identity row")
            return None
        parent_full_rows[p] = int(hits[0])

    return {
        "tables": tables,
        "irr_idx": irr_idx,
        "sym_idx": sym_idx,
        "q_irr": q_irr_use,
        "qfr_full": qfr_full,
        "parent_src_rows": parent_src_rows,
        "parent_full_rows": parent_full_rows,
        "GS_ext": GS_ext,
        "slot_map": slot_map,
        "n_sym_spatial": n_sp,
        "nq_irr": nq_irr,
        "nq_full": nq_full,
    }


def _read_zg_rows(zg_tiles, rows_np, sharding, mesh_xy: Mesh):
    """Read a contiguous or scattered list of q rows from ``zx['ZG']``."""
    rows = np.asarray(rows_np, dtype=np.int64).ravel()
    nb = int(rows.size)
    if nb == 0:
        raise ValueError("_read_zg_rows: empty row selection")
    if np.array_equal(rows, np.arange(int(rows[0]), int(rows[0]) + nb)):
        return zg_tiles.read_q_slab(int(rows[0]), nb, sharding=sharding)
    chunks = [zg_tiles.read_q_slab(int(r), 1, sharding=sharding) for r in rows]
    return _concat_axis0_fn(sharding)(*chunks)


def _prepare_coarse_q_chunk_work(
    q_chunk: int,
    nq_work: int,
    n_mu: int,
    gpad: int,
    ndev: int,
    room_bytes,
) -> int:
    """Per-rank-budgeted q-chunk size for :func:`prepare_coarse`.

    ``ZG`` (``(n_mu, gpad)``) and ``S``/``V_SRc``/``V_delta`` (``(n_mu, n_mu)``)
    are 2D-sharded across all ``ndev`` devices, so per-device bytes scale as
    ``1 / ndev`` (never ``* ndev``) and overflow floors at ``1`` (never
    ``ndev``).
    """
    per_q_dev = max(
        1,
        (2 * int(n_mu) * int(gpad) * 16 + 4 * int(n_mu) * int(n_mu) * 16)
        // max(1, int(ndev)),
    )
    if isinstance(room_bytes, (int, float, np.integer, np.floating)):
        room_f = float(room_bytes)
        if not np.isfinite(room_f):
            cap_q = max(1, int(nq_work))
        else:
            cap_q = max(1, int(0.5 * max(0.0, room_f)) // per_q_dev)
    else:
        cap_q = 1
    return max(1, min(int(q_chunk), int(nq_work), cap_q))


_FIT_COL_COMPILED_CACHE_MAXSIZE = 32
_FIT_COL_COMPILED_CACHE: OrderedDict = OrderedDict()


_TIKHONOV_LANCZOS_STEPS = 48


def _build_face_lanczos_lam_max(mesh_xy: Mesh, n_mu: int,
                                max_steps: int = _TIKHONOV_LANCZOS_STEPS):
    """Build jitted 2D-face deterministic CGS2 Lanczos ``lam_max`` estimator.

    Runs directly on ``C_h: P(None, 'x', 'y')`` with ``O(nb * n_mu / py)``
    vectors per rank (zero ``O(n_mu^2)`` replication).  Every inner product
    uses ``lxkit.ordered_psum(..., 'y')`` so all ranks agree bit-for-bit on
    ``(lam_max, converged)``.
    """
    from distrib_la import eigh_local
    from lxkit import ordered_psum

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    m = min(int(max_steps), int(n_mu))
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())

    def _local_lanczos(C_loc):
        nb_loc, n_y = int(C_loc.shape[0]), int(C_loc.shape[2])
        real_dtype = jnp.real(jnp.zeros((), dtype=C_loc.dtype)).dtype
        if m <= 0:
            return jnp.zeros((nb_loc,), dtype=real_dtype), jnp.zeros((nb_loc,), dtype=jnp.bool_)

        # Deterministic non-periodic positive-DC probe constructed inside trace.
        y_idx = lax.axis_index("y") * n_y + jnp.arange(n_y, dtype=jnp.int32)
        y_f = y_idx.astype(real_dtype)
        v0_r = 1.0 + 0.5 * jnp.cos(0.713 * y_f + 0.3) + 0.37 * jnp.sin(1.6180339887 * y_f + 0.7)
        v0_sq = ordered_psum(jnp.sum(v0_r * v0_r), "y")
        v0_1d = (v0_r / jnp.sqrt(jnp.maximum(v0_sq, 1.0e-300))).astype(C_loc.dtype)
        v0_loc = jnp.broadcast_to(v0_1d[None, :], (nb_loc, n_y))

        def _matvec(v_loc):
            y_x = ordered_psum(jnp.einsum("bxy,by->bx", C_loc, v_loc), "y")
            if px == 1 and py == 1:
                return y_x
            if px == py:
                return to_transpose_partner(y_x, px)
            # Non-square fallback: leading axis=0 all_gather (nonnegative axis).
            y_t = jnp.swapaxes(y_x, 0, 1)
            y_full = lax.all_gather(y_t, "x", axis=0, tiled=True)
            y_sl = lax.dynamic_slice_in_dim(y_full, lax.axis_index("y") * n_y, n_y, axis=0)
            return jnp.swapaxes(y_sl, 0, 1)

        V_init = jnp.zeros((m, nb_loc, n_y), dtype=C_loc.dtype)
        al_init = jnp.zeros((m, nb_loc), dtype=real_dtype)
        be_init = jnp.zeros((m, nb_loc), dtype=real_dtype)
        scale_init = jnp.zeros((nb_loc,), dtype=real_dtype)

        def _step(j, carry):
            v_cur, V_acc, al_acc, be_acc, scale_acc = carry
            V_acc = V_acc.at[j].set(v_cur)
            w = _matvec(v_cur)
            c1 = ordered_psum(jnp.einsum("kby,by->kb", jnp.conj(V_acc), w), "y")
            al_j = jnp.real(c1[j])
            w = w - jnp.einsum("kb,kby->by", c1, V_acc)
            c2 = ordered_psum(jnp.einsum("kby,by->kb", jnp.conj(V_acc), w), "y")
            w = w - jnp.einsum("kb,kby->by", c2, V_acc)
            be_sq = ordered_psum(jnp.sum(w.real * w.real + w.imag * w.imag, axis=-1), "y")
            be_j = jnp.sqrt(jnp.maximum(be_sq, 0.0))
            scale_new = jnp.maximum(scale_acc, jnp.abs(al_j))
            active = be_j > jnp.maximum(1.0e-14 * scale_new, 1.0e-300)
            v_next = jnp.where(
                active[:, None],
                w / jnp.where(active, be_j, 1.0)[:, None],
                0.0,
            )
            al_acc = al_acc.at[j].set(al_j)
            be_acc = be_acc.at[j].set(jnp.where(active, be_j, 0.0))
            return v_next, V_acc, al_acc, be_acc, scale_new

        _, V_fin, al_fin, be_fin, _ = lax.fori_loop(
            0, m, _step, (v0_loc, V_init, al_init, be_init, scale_init),
        )
        idx_m = jnp.arange(m, dtype=jnp.int32)
        T = jnp.zeros((nb_loc, m, m), dtype=real_dtype)
        T = T.at[:, idx_m, idx_m].set(al_fin.T)
        if m > 1:
            idx_o = jnp.arange(m - 1, dtype=jnp.int32)
            off = be_fin[:-1].T
            T = T.at[:, idx_o, idx_o + 1].set(off)
            T = T.at[:, idx_o + 1, idx_o].set(off)

        th, U = eigh_local(T)
        th_max = th[:, -1]
        th_min = th[:, 0]
        if m > 1:
            th_prev, _ = eigh_local(T[:, :-1, :-1])
            d_th = jnp.abs(th_max - th_prev[:, -1]) / jnp.maximum(jnp.abs(th_max), 1.0e-300)
        else:
            d_th = jnp.zeros_like(th_max)

        u_top = U[:, :, -1].astype(C_loc.dtype)
        v_top = jnp.einsum("bm,mby->by", u_top, V_fin)
        v_top_sq = ordered_psum(
            jnp.sum(v_top.real * v_top.real + v_top.imag * v_top.imag, axis=-1), "y",
        )
        r_vec = _matvec(v_top) - th_max[:, None] * v_top
        r_sq = ordered_psum(
            jnp.sum(r_vec.real * r_vec.real + r_vec.imag * r_vec.imag, axis=-1), "y",
        )
        res = jnp.sqrt(jnp.maximum(r_sq, 0.0)) / jnp.maximum(
            jnp.abs(th_max) * jnp.sqrt(jnp.maximum(v_top_sq, 1.0e-300)), 1.0e-300,
        )
        conv_ok = (res <= 1.0e-11)
        ok = (
            jnp.isfinite(th_max)
            & jnp.isfinite(th_min)
            & jnp.isfinite(res)
            & jnp.isfinite(d_th)
            & (th_max > 1.0e-140)
            & (v_top_sq > 0.5)
            & conv_ok
            & (th_min >= -2.0 * th_max)
        )
        if px * py > 1:
            is_r0 = (lax.axis_index("x") == 0) & (lax.axis_index("y") == 0)
            th_max = lax.psum(
                jnp.where(is_r0, th_max, jnp.zeros_like(th_max)),
                ("x", "y"),
            )  # exact-reduce: rank-(0,0) lam_max broadcast
            ok = lax.pmin(ok.astype(jnp.int32), ("x", "y")) != 0
        return th_max, ok

    _sh = shard_map(
        _local_lanczos, mesh=mesh_xy,
        in_specs=P(None, "x", "y"), out_specs=(P(), P()),
        check_vma=False,
    )
    return jax.jit(_sh, in_shardings=face3, out_shardings=(rep, rep))


def _build_face_shift_diag(mesh_xy: Mesh, eps_tik: float):
    """Build jitted 2D-face complex diagonal shift ``(C + i*eps_tik*lam_max*I, C)``."""
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())
    eps_f = float(eps_tik)

    def _shift_local(c_loc, lam_max):
        n_x, n_y = int(c_loc.shape[1]), int(c_loc.shape[2])
        x_idx = lax.axis_index("x") * n_x + jnp.arange(n_x, dtype=jnp.int32)
        y_idx = lax.axis_index("y") * n_y + jnp.arange(n_y, dtype=jnp.int32)
        diag_mask = (x_idx[:, None] == y_idx[None, :])
        c_dtype = jnp.result_type(c_loc.dtype, jnp.complex64)
        c_c = c_loc.astype(c_dtype)
        shift = (1j * (eps_f * lam_max).astype(c_dtype))[:, None, None]
        return jnp.where(diag_mask[None, :, :], c_c + shift, c_c), c_c

    _sh = shard_map(
        _shift_local, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P()),
        out_specs=(P(None, "x", "y"), P(None, "x", "y")),
        check_vma=False,
    )
    return jax.jit(_sh, in_shardings=(face3, rep), out_shardings=(face3, face3))


def _build_face_all_finite(mesh_xy: Mesh):
    """Build jitted all-rank finiteness check on ``P(None, 'x', 'y')`` returning ``P()``."""
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())

    @partial(jax.jit, in_shardings=face3, out_shardings=rep)
    def _all_finite(x):
        return jnp.all(jnp.isfinite(x))

    return _all_finite


@lru_cache(maxsize=32)
def _prepare_coarse_split_kernel(
    mesh_xy: Mesh,
    nb: int,
    n_mu: int,
    n_mu_logical: int,
    ngkmax: int,
    gpad: int,
    use_bundle_vq_lr: bool,
    eps_tik: float,
    eigh_backend: str,
    distrib_la_batched_route: str,
    room_eigh_b: int | object,
    room_gemm_b: int,
    force_distrib_la: bool = False,
):
    """Module-cached ``(compute_S, herm, split)`` kernels for :func:`prepare_coarse`.

    Computes the smooth rational Tikhonov filter
    ``S_q = C_q^2 (C_q^2 + alpha^2 I)^{-1}`` (``alpha = eps_tik * lam_max``)
    via one complex-shifted LU solve ``(C_q + i alpha I) X = C_q`` followed by
    ``S_q = 0.5 * (X + X^H)`` (exact algebraic identity with
    ``kappa(C_q + i alpha I) ~ 1 / eps_tik``, avoiding both ``O(N_mu^3)``
    ``eigh(C_q)`` and the ``R diag(g) R^H`` GEMM), with automatic exact
    fallback to ``eigh`` whenever Lanczos does not certify ``lam_max``,
    ``eps_tik <= 0``, ``solve_lu`` is unavailable, or ``S_q`` is non-finite.
    """
    from distrib_la import (analytic_op_bytes, cuda_lhs_jit,
                            matmul as _face_mm, mesh_platform)
    from lxkit import memory as _lx_mem

    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))
    zg_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))
    fplan = linalg_plan("eigh", mesh_xy, backend=eigh_backend, n=n_mu,
                        batched_route=distrib_la_batched_route,
                        budget_bytes=room_eigh_b)
    mm = partial(_face_mm, mesh=mesh_xy, batched_route="auto",
                 budget_bytes=room_gemm_b)
    herm = _hermitize_face3_fn(mesh_xy)
    out = _ns(mesh_xy, P(None, "x", "y"), (nb, n_mu, n_mu),
              "prepare_coarse.face_S")

    # Resolve optional solve_lu fast path (preserving exact eigh fallback).
    lu_plan = None
    be_req = str(eigh_backend).strip().lower()
    rt_req = str(distrib_la_batched_route).strip().lower()
    _force_distrib = bool(force_distrib_la) or bool(_lx_mem.force_distributed_la())
    if float(eps_tik) >= 1.0e-6 and be_req != "elpa":
        try:
            if be_req in ("auto", "off", "native"):
                local_lu_need = analytic_op_bytes(
                    "solve_lu", n_mu, np.complex128, nb=nb,
                    mesh=mesh_xy, include_face=True,
                )
                _room_int = int(room_eigh_b)
                if (
                    rt_req in ("auto", "batch_reshard")
                    and not _force_distrib
                    and _room_int > 0
                    and local_lu_need <= int(0.84 * _room_int)
                ):
                    lu_plan = linalg_plan(
                        "solve_lu", mesh_xy, backend="off", n=n_mu,
                        batched_route="batch_reshard", budget_bytes=room_eigh_b,
                    )
                else:
                    fb_rt = "auto" if rt_req == "batch_reshard" else rt_req
                    cand = linalg_plan(
                        "solve_lu", mesh_xy, backend=("off" if be_req == "native" else be_req),
                        n=n_mu, batched_route=fb_rt, budget_bytes=room_eigh_b,
                    )
                    if cand.is_native and cand.batched_route != "batch_reshard":
                        lu_plan = linalg_plan(
                            "solve_lu", mesh_xy, backend="native2d", n=n_mu,
                            batched_route="auto", budget_bytes=room_eigh_b,
                        )
                    else:
                        lu_plan = cand
            elif be_req in ("distributed", "cusolvermp", "scalapack", "one_device"):
                try:
                    lu_plan = linalg_plan(
                        "solve_lu", mesh_xy, backend=be_req, n=n_mu,
                        batched_route=rt_req, budget_bytes=room_eigh_b,
                    )
                except RuntimeError:
                    if be_req == "distributed" and mesh_platform(mesh_xy) == "cpu":
                        lu_plan = linalg_plan(
                            "solve_lu", mesh_xy, backend="native2d", n=n_mu,
                            batched_route=rt_req, budget_bytes=room_eigh_b,
                        )
                    else:
                        lu_plan = None
        except (ValueError, RuntimeError):
            lu_plan = None

    lanczos_lam_max = (
        _build_face_lanczos_lam_max(mesh_xy, n_mu)
        if lu_plan is not None else None
    )
    shift_diag = (
        _build_face_shift_diag(mesh_xy, float(eps_tik))
        if lu_plan is not None else None
    )
    all_finite_face = (
        _build_face_all_finite(mesh_xy)
        if lu_plan is not None else None
    )

    @cuda_lhs_jit(mesh_xy, out_shardings=out)
    def eigh_to_S(lam, R):
        # S_q = R g_ε(Λ) R^H  (exact eigh fallback; §12.3)
        lam_max = lam.max(axis=1, keepdims=True)
        denom = lam ** 2 + (eps_tik * lam_max) ** 2
        g = jnp.where(denom > 0.0, lam ** 2 / jnp.where(denom > 0.0, denom, 1.0), 0.0)
        return mm(R * g[:, None, :], R, transb="C")

    @partial(jax.jit, in_shardings=face3, out_shardings=face3)
    def _real_part_face(x):
        return jnp.real(x)

    def compute_S(c_h):
        if lu_plan is not None:
            lam_max, ok_lancz = lanczos_lam_max(c_h)
            if bool(jnp.all(ok_lancz)):
                a_shift, rhs = shift_diag(c_h, lam_max)
                x_sol = lu_plan.batched(a_shift, rhs, donate=True)
                del a_shift, rhs
                s_mat = herm(x_sol)
                del x_sol
                if not jnp.iscomplexobj(c_h):
                    s_real = _real_part_face(s_mat)
                    del s_mat
                    s_mat = s_real
                if bool(all_finite_face(s_mat)):
                    return s_mat
                del s_mat
        lam, R = fplan.batched(c_h)
        return eigh_to_S(lam, R)

    compute_S.fplan = fplan
    compute_S.lu_plan = lu_plan

    if use_bundle_vq_lr:
        @cuda_lhs_jit(mesh_xy, out_shardings=(out, zg_sh))
        def split(S, ZGq, V_ref_b, v_lr, idx, qfr_b, GS_f, rmu):
            if gpad > ngkmax:
                ZGq = jnp.pad(ZGq, ((0, 0), (0, 0), (0, gpad - ngkmax)))
                v_lr = jnp.pad(v_lr, ((0, 0), (0, gpad - ngkmax)))
            ZG = jax.lax.with_sharding_constraint(ZGq, face3)
            live_mu = jnp.arange(n_mu) < n_mu_logical
            ZG = jnp.where(live_mu[None, :, None], ZG, 0)
            V_ref_b = jnp.where(
                live_mu[None, :, None] & live_mu[None, None, :],
                V_ref_b.astype(ZG.dtype), 0,
            )
            Sc = jnp.conj(S)
            # Exact bare V_qmunu minus low-G slab shell V_LR (q=0 G=0 already 0 in both).
            V_lr = mm(jnp.conj(ZG) * v_lr[:, None, :], ZG, transb="T")
            V_delta = V_ref_b - V_lr
            V_SRc = mm(mm(Sc, V_delta), Sc)
            zt = mm(S, ZG)
            zt_ext = jnp.concatenate(
                [zt, jnp.zeros((zt.shape[0], n_mu, 1), zt.dtype)], axis=2)
            ztg = jnp.take_along_axis(zt_ext, idx[:, None, :], axis=2)
            qG = qfr_b[:, None, :] + GS_f[None, :, :]
            ph = jnp.exp(2j * jnp.pi * jnp.einsum("mi,bgi->bmg", rmu, qG))
            return V_SRc, ph * ztg
    else:
        @cuda_lhs_jit(mesh_xy, out_shardings=(out, zg_sh))
        def split(S, ZGq, v_ref, v_lr, idx, qfr_b, GS_f, rmu):
            if gpad > ngkmax:
                ZGq = jnp.pad(ZGq, ((0, 0), (0, 0), (0, gpad - ngkmax)))
                v_ref = jnp.pad(v_ref, ((0, 0), (0, gpad - ngkmax)))
                v_lr = jnp.pad(v_lr, ((0, 0), (0, gpad - ngkmax)))
            ZG = jax.lax.with_sharding_constraint(ZGq, face3)
            ZG = jnp.where(jnp.arange(n_mu)[None, :, None] < n_mu_logical, ZG, 0)
            Sc = jnp.conj(S)
            # V_ref − V_LR in ONE GEMM: conj(ZG) * (v_ref - v_lr) @ ZG^T
            V_delta = mm(jnp.conj(ZG) * (v_ref - v_lr)[:, None, :], ZG, transb="T")
            V_SRc = mm(mm(Sc, V_delta), Sc)
            zt = mm(S, ZG)
            zt_ext = jnp.concatenate(
                [zt, jnp.zeros((zt.shape[0], n_mu, 1), zt.dtype)], axis=2)
            ztg = jnp.take_along_axis(zt_ext, idx[:, None, :], axis=2)
            qG = qfr_b[:, None, :] + GS_f[None, :, :]
            ph = jnp.exp(2j * jnp.pi * jnp.einsum("mi,bgi->bmg", rmu, qG))
            return V_SRc, ph * ztg

    return compute_S, herm, split


@lru_cache(maxsize=32)
def _prepare_coarse_fit_columns_kernel(mesh_xy: Mesh, n_mu: int, n_mu_logical: int):
    """Module-cached fit-column reshard + logical-row mask for :func:`prepare_coarse`."""
    mu3 = NamedSharding(mesh_xy, P(None, None, ("x", "y")))

    @partial(jax.jit, out_shardings=mu3)
    def _fit_columns(f):
        # Mask before any host copy, including NaN poison in carrier rows.
        return jnp.where(jnp.arange(n_mu)[None, None, :] < n_mu_logical,
                         f.transpose(0, 2, 1), 0)

    return _fit_columns


@lru_cache(maxsize=32)
def _pad_axis0_edge_fn(mesh_xy: Mesh, spec, n_cur: int, n_target: int):
    """Cached edge-pad on axis 0 preserving sharding ``spec`` (tail chunk alignment)."""
    sh = NamedSharding(mesh_xy, spec)
    pad_n = int(n_target) - int(n_cur)

    @partial(jax.jit, out_shardings=sh)
    def _pad(x):
        return jnp.pad(x, ((0, pad_n),) + ((0, 0),) * (x.ndim - 1), mode="edge")

    return _pad


@lru_cache(maxsize=32)
def _slice_axis0_fn(mesh_xy: Mesh, spec, n_keep: int):
    """Cached prefix slice on axis 0 preserving sharding ``spec``."""
    sh = NamedSharding(mesh_xy, spec)

    @partial(jax.jit, out_shardings=sh)
    def _sl(x):
        return x[:n_keep]

    return _sl


def prepare_coarse(zx, C_q, mesh_xy: Mesh, *, alpha=ALPHA, eps_tik=EPS_TIK,
                   eigh_backend: str = "auto", q_chunk: int = 48,
                   distrib_la_batched_route: str = "auto",
                   keep_host_mirrors: bool = True, degrees=None,
                   fit_ecut=None, room_bytes: int | None = None):
    """STAGE 1.  Returns the coarse-side bundle ``prep``:
      S        (nq, n_μ, n_μ)  Tikhonov cleaning operators S_q (host copy,
                               nulls only) — ``None`` without host mirrors
      V_SRc    (nq, n_μ, n_μ)  cleaned short-range tiles — DEVICE stack,
                               sharded ``P(None,'x','y')`` (the stencil data)
      V_SRc_np (nq, n_μ, n_μ)  host copy (LOO ladders / metrics) — ``None``
                               without host mirrors
      GS       (3, nG)         fixed LR Miller superset 𝒢(α), G_z-trimmed
                               to the fitted channels (:func:`lr_gset`)
      Fch      {(μ0, μ1): (nq, nG, μ1-μ0)} phase-factored LR samples,
                               host blocks owned by this process only
      W        (nq, nG)        LSQ weights v_LR(q+G) (head slot → 0)
      gz_cols  {gz: cols}      per-G_z column index into GS
      qfr      (nq_full, 3)    full-BZ coarse q grid matching V_SRc/Fch/W

    When ``zx`` carries authenticated ``qirr_tables`` + ``sym_matrices``
    (whether ``zeta_q.h5`` itself is IBZ or full-BZ), ``eigh(C_q)``, ``S_q``,
    ``V_SRc``, and ``Fch`` execute strictly on ``q_irr`` (``|G|×`` faster and
    ``|G|×`` less ζ I/O), unfolding the derived ``V_SRc`` and ``Fch`` on device
    via the canonical symmetry service.
    """
    n_mu = int(zx["n_mu"])
    ngkmax = int(zx["ngkmax"])
    ndev = int(mesh_xy.devices.size)
    if n_mu % ndev:
        raise ValueError('prepare_coarse needs the canonical all-rank centroid carrier')
    n_mu_logical = int(zx.get('n_mu_logical', n_mu))
    if not 0 <= n_mu_logical <= n_mu:
        raise ValueError('prepare_coarse: invalid logical centroid count')
    if keep_host_mirrors:
        _diagnostic_host_bound('prepare_coarse host mirrors',
                               32 * int(zx["nq"]) * n_mu * n_mu)
    assert np.max(np.abs(zx["qfr"][:, 2])) < 1e-12, "slab pipeline needs q_z=0"
    use_bundle_vq_lr = (zx.get("zeta_source") == "bundle_vq_lr")
    if fit_ecut is None and use_bundle_vq_lr and zx.get("vq_lr_e_cut_fit") is not None:
        fit_ecut = float(zx["vq_lr_e_cut_fit"])
    degrees = lr_fit_degrees(zx, e_cut=fit_ecut) if degrees is None else degrees
    GS = lr_gset(zx, alpha)
    nG = int(GS.shape[1])

    ibz_plan = _prepare_ibz_plan(zx, GS)
    if ibz_plan is not None:
        nq_work = int(ibz_plan["nq_irr"])
        nq_full = int(ibz_plan["nq_full"])
        qfr_work = ibz_plan["q_irr"]
        qfr_full = ibz_plan["qfr_full"]
        src_rows = ibz_plan["parent_src_rows"]
        GS_work = ibz_plan["GS_ext"]
    else:
        nq_work = int(zx["nq"])
        nq_full = nq_work
        qfr_work = zx["qfr"]
        qfr_full = zx["qfr"]
        src_rows = np.arange(nq_work, dtype=np.int32)
        GS_work = GS

    if keep_host_mirrors and nq_full > int(zx["nq"]):
        _diagnostic_host_bound('prepare_coarse host mirrors', 32 * nq_full * n_mu * n_mu)

    # ── host geometry/kernel prep (cheap per-q numpy vector math) ────────
    # v rows zero-padded to ngkmax (``v_sphere_padded``): pad channels
    # multiply the (possibly junk) stored ZG columns beyond ngk[q] to exact
    # zeros.  Superset slots outside the sphere map to the appended zero
    # column (slot ngkmax).
    v_ref_all = None if use_bundle_vq_lr else v_sphere_padded(zx)
    v_lr_all = v_sphere_padded(zx, kind="slab_lr", alpha=alpha)
    if ibz_plan is not None and int(v_lr_all.shape[0]) != nq_work:
        if v_ref_all is not None:
            v_ref_all = v_ref_all[src_rows]
        v_lr_all = v_lr_all[src_rows]
    idx_all = np.empty((nq_work, int(GS_work.shape[1])), dtype=np.int64)
    n_out = 0
    for j in range(nq_work):
        sq = int(src_rows[j])
        idx = _sphere_slot(zx, sq, GS_work)
        n_out += int(np.sum(idx < 0))
        idx_all[j] = np.where(idx < 0, ngkmax, idx)

    W = np.empty((nq_full, nG), dtype=np.float64)
    for q in range(nq_full):
        W[q] = v_slab_on_set(zx, qfr_full[q], GS, kind="slab_lr", alpha=alpha)

    rmu_np = np.where(np.arange(n_mu)[:, None] < n_mu_logical,
                      np.asarray(zx["rmu_frac"], dtype=np.float64), 0.0)
    GS_f_np = np.asarray(GS_work.T, dtype=np.float64)

    from lxkit import memory
    from distrib_la import room_or_exhausted
    from common.gpu_utils import device_budget_bytes
    from runtime.padding import padded_axis
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())
    zg_sh = NamedSharding(mesh_xy, P(None, ("x", "y"), None))
    rmu = device_put_process_local(rmu_np, rep)            # (n_μ, 3)
    GS_f = device_put_process_local(GS_f_np, rep)          # (nG_work, 3)
    gpad = int(padded_axis(ngkmax, mesh_xy, spec=P(None, "x", "y"), axis=2,
                           name="VQ interpolation sphere G").carrier)
    _coarse_budget = int(device_budget_bytes())
    _coarse_room_raw = (
        max(0, int(room_bytes)) if room_bytes is not None else int(memory.room(bucketed=False))
    )
    _coarse_room_bucket = int(memory.bucket(_coarse_room_raw))
    _coarse_room_chunk = room_or_exhausted(
        _coarse_room_bucket, stage="BSE V(q) coarse chunk",
        priced_bytes=max(0, _coarse_budget - _coarse_room_bucket),
        available_bytes=_coarse_budget,
    )
    _coarse_room_eigh = room_or_exhausted(
        _coarse_room_bucket, stage="BSE V(q) coarse eigh",
        priced_bytes=max(0, _coarse_budget - _coarse_room_bucket),
        available_bytes=_coarse_budget,
    )
    _coarse_room_gemm = int(room_or_exhausted(
        _coarse_room_bucket, stage="BSE V(q) coarse GEMM",
        priced_bytes=max(0, _coarse_budget - _coarse_room_bucket),
        available_bytes=_coarse_budget,
    ))
    q_chunk_work = _prepare_coarse_q_chunk_work(
        q_chunk, nq_work, n_mu, gpad, ndev,
        _coarse_room_chunk,
    )
    batch_q = min(int(q_chunk_work), int(nq_work))
    compute_S, herm, split = _prepare_coarse_split_kernel(
        mesh_xy, batch_q, int(n_mu), int(n_mu_logical), int(ngkmax), int(gpad),
        bool(use_bundle_vq_lr), float(eps_tik), str(eigh_backend),
        str(distrib_la_batched_route),
        _coarse_room_eigh,
        int(_coarse_room_gemm),
        bool(memory.force_distributed_la()),
    )

    S_np = (np.empty((nq_full, n_mu, n_mu), dtype=np.complex128)
            if keep_host_mirrors else None)
    V_SRc_np = (np.empty((nq_full, n_mu, n_mu), dtype=np.complex128)
                if keep_host_mirrors else None)
    V_dev_chunks = []
    S_dev_chunks = []
    F_irr_chunks = []
    mu3 = NamedSharding(mesh_xy, P(None, None, ('x', 'y')))
    mu2 = NamedSharding(mesh_xy, P(None, ('x', 'y')))
    mu_slices = {((idx[-1].start or 0), (idx[-1].stop or n_mu))
                 for idx in mu3.addressable_devices_indices_map((nq_full, nG, n_mu)).values()}
    Fch = {(lo, hi): np.empty((nq_full, nG, hi - lo), dtype=np.complex128)
           for lo, hi in sorted(mu_slices)}

    fit_columns = _prepare_coarse_fit_columns_kernel(mesh_xy, int(n_mu), int(n_mu_logical))

    def save_fit_columns(sl, f, nb_keep: int | None = None):
        from runtime.aot_memory import compiled_price
        n_keep = int(sl.stop - sl.start) if nb_keep is None else int(nb_keep)
        sig = (mesh_xy, int(n_mu), int(n_mu_logical), f.shape, f.dtype, f.sharding)
        hit = _FIT_COL_COMPILED_CACHE.get(sig)
        if hit is None:
            executable = fit_columns.lower(f).compile()
            price = compiled_price(compiled=executable, ranks=ndev, face=True,
                                   source='VQ fit-column reshard and logical mask')
            _FIT_COL_COMPILED_CACHE[sig] = (executable, price)
            _FIT_COL_COMPILED_CACHE.move_to_end(sig)
            while len(_FIT_COL_COMPILED_CACHE) > _FIT_COL_COMPILED_CACHE_MAXSIZE:
                _FIT_COL_COMPILED_CACHE.popitem(last=False)
        else:
            _FIT_COL_COMPILED_CACHE.move_to_end(sig)
            executable, price = hit
        memory.admit('BSE V(q) fit columns', (('centroid shards', price),),
                     _coarse_room_raw)
        local = executable(f)
        error = None
        try:
            for shard in local.addressable_shards:
                mu = shard.index[-1]
                key = (mu.start or 0, mu.stop or n_mu)
                Fch[key][sl] = np.asarray(shard.data)[:n_keep]
        except Exception as exc:
            error = exc
        agree_io_error(error, path='VQ local fit',
                       stage=f'vq_interp.fit_columns.{sl.start}.{sl.stop}')

    # Slice C_q down to nq_work parent rows if caller supplied full-BZ C_q with IBZ plan.
    if ibz_plan is not None and int(C_q.shape[0]) != nq_work:
        if isinstance(C_q, jax.Array):
            C_q_work = _take_axis0_sharded_fn(mesh_xy, P(None, "x", "y"))(
                C_q, device_put_process_local(src_rows, rep))
        else:
            C_q_work = C_q[src_rows]
    else:
        C_q_work = C_q

    import contextlib
    with contextlib.ExitStack() as _v_stack:
        _v_mem = None
        _v_rows = None
        _v_io = None
        _v_ds_dtype = None
        if use_bundle_vq_lr:
            kg_v = np.asarray(zx["kgrid"], dtype=np.int64)
            ki_v = np.rint(qfr_work * kg_v[None, :]).astype(np.int64) % kg_v[None, :]
            v_full_rows = (
                (ki_v[:, 0] * kg_v[1] + ki_v[:, 1]) * kg_v[2] + ki_v[:, 2]
            ).astype(np.int32)
            if zx.get("Vqmunu") is not None:
                _v_mem = zx["Vqmunu"]
                if int(_v_mem.shape[0]) == nq_work and nq_work < nq_full:
                    _v_rows = np.arange(nq_work, dtype=np.int32)
                else:
                    _v_rows = v_full_rows
            else:
                from file_io.commit_state import open_h5_settled, rank0_read_payload
                from file_io.restart_bundle import read_interaction
                from file_io.slab_io import SlabIO

                rst_path = str(zx["restart_file"])

                def _probe_v():
                    from symmetry_maps import dataset_q_storage, read_tables
                    with open_h5_settled(rst_path, "r") as fh:
                        if "V_qmunu" not in fh:
                            raise ValueError(
                                f"prepare_coarse: {rst_path} lacks V_qmunu required "
                                "for zeta-free V_delta = V_qmunu - V_LR."
                            )
                        ds = fh["V_qmunu"]
                        st = str(dataset_q_storage(ds))
                        q_irr_v = None
                        if st == "ibz":
                            q_irr_v = np.asarray(read_tables(fh, "V_qmunu").q_irr_frac, dtype=np.float64)
                        return tuple(int(s) for s in ds.shape), np.dtype(ds.dtype), st, q_irr_v

                v_shape, v_dtype, v_storage, v_q_irr = rank0_read_payload(
                    rst_path, stage="vq_interp.prepare_coarse.probe_v",
                    read=_probe_v, mesh=mesh_xy,
                )
                ibz_direct = (
                    v_storage == "ibz"
                    and len(v_shape) == 3
                    and int(v_shape[0]) == nq_work
                    and v_q_irr is not None
                    and v_q_irr.shape == qfr_work.shape
                    and float(np.max(np.abs((v_q_irr - qfr_work) - np.rint(v_q_irr - qfr_work)))) < 1e-10
                )
                if ibz_direct:
                    _v_io = _v_stack.enter_context(SlabIO(rst_path, mode="r", mesh=mesh_xy))
                    _v_ds_dtype = v_dtype
                    _v_rows = np.arange(nq_work, dtype=np.int32)
                elif v_storage != "ibz" and len(v_shape) == 3 and int(v_shape[0]) == nq_full:
                    _v_io = _v_stack.enter_context(SlabIO(rst_path, mode="r", mesh=mesh_xy))
                    _v_ds_dtype = v_dtype
                    _v_rows = v_full_rows
                else:
                    _v_mem = read_interaction(rst_path, "bare", mesh_xy)
                    _v_rows = v_full_rows

        def _get_v_ref_chunk(sl_q):
            if _v_mem is not None:
                rows_q = _v_rows[sl_q]
                if isinstance(_v_mem, jax.Array):
                    return _take_axis0_sharded_fn(mesh_xy, P(None, "x", "y"))(
                        _v_mem, device_put_process_local(rows_q, rep))
                return device_put_process_local(np.asarray(_v_mem[rows_q], dtype=np.complex128), face3)
            rows_q = np.asarray(_v_rows[sl_q], dtype=np.int64).ravel()
            nb_q = int(rows_q.size)
            if np.array_equal(rows_q, np.arange(int(rows_q[0]), int(rows_q[0]) + nb_q)):
                return _v_io.read_slab(
                    "V_qmunu", shape=(nb_q, n_mu, n_mu), dtype=_v_ds_dtype,
                    offset=(int(rows_q[0]), 0, 0), mesh=mesh_xy,
                    partition_spec=P(None, "x", "y"),
                )
            parts = [
                _v_io.read_slab(
                    "V_qmunu", shape=(1, n_mu, n_mu), dtype=_v_ds_dtype,
                    offset=(int(r), 0, 0), mesh=mesh_xy,
                    partition_spec=P(None, "x", "y"),
                )
                for r in rows_q
            ]
            return _concat_axis0_fn(face3)(*parts)

        for q0 in range(0, nq_work, q_chunk_work):
            sl = slice(q0, min(q0 + q_chunk_work, nq_work))
            nb_lead = sl.stop - sl.start
            pad_q = batch_q - nb_lead
            c_in = C_q_work[sl]
            if not isinstance(c_in, jax.Array):
                c_in = device_put_process_local(np.asarray(c_in), face3)
            zg_b = _read_zg_rows(zx["ZG"], src_rows[sl], zg_sh, mesh_xy)
            if use_bundle_vq_lr:
                v_ref_arg = _get_v_ref_chunk(sl)
            else:
                v_ref_np = v_ref_all[sl]
                if pad_q > 0:
                    v_ref_np = np.pad(v_ref_np, ((0, pad_q), (0, 0)), mode="edge")
                v_ref_arg = device_put_process_local(v_ref_np, rep)
            v_lr_np = v_lr_all[sl]
            idx_np = idx_all[sl]
            qfr_np = qfr_work[sl]
            if pad_q > 0:
                c_in = _pad_axis0_edge_fn(mesh_xy, face3.spec, nb_lead, batch_q)(c_in)
                zg_b = _pad_axis0_edge_fn(mesh_xy, zg_sh.spec, nb_lead, batch_q)(zg_b)
                if use_bundle_vq_lr:
                    v_ref_arg = _pad_axis0_edge_fn(mesh_xy, face3.spec, nb_lead, batch_q)(v_ref_arg)
                v_lr_np = np.pad(v_lr_np, ((0, pad_q), (0, 0)), mode="edge")
                idx_np = np.pad(idx_np, ((0, pad_q), (0, 0)), mode="edge")
                qfr_np = np.pad(qfr_np, ((0, pad_q), (0, 0)), mode="edge")
            S_b = compute_S(herm(c_in))
            V_b, F_b = split(
                S_b, zg_b,
                v_ref_arg,
                device_put_process_local(v_lr_np, rep),
                device_put_process_local(idx_np, rep),
                device_put_process_local(qfr_np, rep),
                GS_f, rmu)
            if ibz_plan is not None:
                if pad_q > 0:
                    V_b = _slice_axis0_fn(mesh_xy, face3.spec, nb_lead)(V_b)
                    F_b = _slice_axis0_fn(mesh_xy, zg_sh.spec, nb_lead)(F_b)
                    if keep_host_mirrors:
                        S_b = _slice_axis0_fn(mesh_xy, face3.spec, nb_lead)(S_b)
                V_dev_chunks.append(V_b)
                F_irr_chunks.append(F_b)
                if keep_host_mirrors:
                    S_dev_chunks.append(S_b)
            else:
                if keep_host_mirrors:
                    S_np[sl], V_SRc_np[sl] = _to_host(S_b)[:nb_lead], _to_host(V_b)[:nb_lead]
                else:
                    V_dev_chunks.append(
                        _slice_axis0_fn(mesh_xy, face3.spec, nb_lead)(V_b) if pad_q > 0 else V_b)
                save_fit_columns(sl, F_b, nb_lead)

    stencil_sh = _ns(mesh_xy, P(None, "x", "y"), (nq_full, n_mu, n_mu),
                     "prepare_coarse.V_SRc")
    if ibz_plan is not None:
        import symmetry_maps
        from common.staged_reshard import permute_sharded_axis

        t_pad = ibz_plan["tables"].padded(int(n_mu))
        irr_sh = _ns(mesh_xy, P(None, "x", "y"), (nq_work, n_mu, n_mu),
                     "prepare_coarse.V_SRc_irr")
        V_irr_dev = (V_dev_chunks[0] if len(V_dev_chunks) == 1
                     else _concat_axis0_fn(irr_sh)(*V_dev_chunks))
        del V_dev_chunks
        V_SRc_dev = symmetry_maps.unfold_isdf_operator(
            V_irr_dev, irr_idx=t_pad.irr_idx_q, sym_idx=t_pad.sym_idx_q,
            sym_perm=t_pad.sym_perm, L_table=t_pad.L_table,
            q_irr_frac=t_pad.q_irr_frac, mesh_xy=mesh_xy,
            n_sym_spatial=int(t_pad.n_sym_spatial), trs_rule="conj")
        del V_irr_dev
        if keep_host_mirrors:
            S_irr_dev = (S_dev_chunks[0] if len(S_dev_chunks) == 1
                         else _concat_axis0_fn(irr_sh)(*S_dev_chunks))
            del S_dev_chunks
            # S_q = f(C_q) carries the conjugate Bloch wrap exp(-2πi q_p·(L_μ − L_ν)).
            S_full_dev = symmetry_maps.unfold_isdf_operator(
                S_irr_dev, irr_idx=t_pad.irr_idx_q, sym_idx=t_pad.sym_idx_q,
                sym_perm=t_pad.sym_perm, L_table=-np.asarray(t_pad.L_table),
                q_irr_frac=t_pad.q_irr_frac, mesh_xy=mesh_xy,
                n_sym_spatial=int(t_pad.n_sym_spatial), trs_rule="conj")
            S_np[:] = _to_host(S_full_dev)
            V_SRc_np[:] = _to_host(V_SRc_dev)
            del S_irr_dev, S_full_dev

        F_irr_dev = (F_irr_chunks[0] if len(F_irr_chunks) == 1
                     else _concat_axis0_fn(zg_sh)(*F_irr_chunks))
        del F_irr_chunks
        select_fch = _unfold_fch_select_fn(mesh_xy)
        irr_all = ibz_plan["irr_idx"]
        sym_all = ibz_plan["sym_idx"]
        slot_all = ibz_plan["slot_map"]
        trs_all = (sym_all >= int(ibz_plan["n_sym_spatial"]))
        perm_table = np.asarray(t_pad.sym_perm, dtype=np.int32)
        q_chunk_unfold = int(min(q_chunk, nq_full))
        for q0 in range(0, nq_full, q_chunk_unfold):
            sl = slice(q0, min(q0 + q_chunk_unfold, nq_full))
            f_sel = select_fch(
                F_irr_dev,
                device_put_process_local(irr_all[sl], rep),
                device_put_process_local(slot_all[sl], rep),
                device_put_process_local(trs_all[sl], rep))
            perm_b = perm_table[sym_all[sl]]
            f_unfolded = permute_sharded_axis(
                f_sel, axis=1, source_map=perm_b, mesh=mesh_xy,
                spec=P(None, ("x", "y"), None))
            save_fit_columns(sl, f_unfolded, sl.stop - sl.start)
            del f_sel, f_unfolded
        del F_irr_dev
        log.debug(f"  [prep] IBZ q-reduction active: {nq_work}/{nq_full} q solved "
                  f"on device, V_SRc & Fch unfolded via SymMaps.")
    else:
        V_SRc_dev = (device_put_process_local(V_SRc_np, stencil_sh)
                     if keep_host_mirrors
                     else _concat_axis0_fn(stencil_sh)(*V_dev_chunks))
        del V_dev_chunks

    tail = float(np.exp(-zx["zeta_cutoff"] / (4.0 * alpha ** 2)))
    log.debug(f"  [prep] gset({alpha}) = {nG} G; {n_out} out-of-sphere (q,G) "
              f"channels zero-filled; sphere-tail bound {tail:.1e}"
              f"{'' if keep_host_mirrors else '; host mirrors dropped'}")
    return {"alpha": alpha, "eps_tik": eps_tik, "GS": GS, "S": S_np,
            "V_SRc": V_SRc_dev, "V_SRc_np": V_SRc_np, "Fch": Fch, "W": W,
            "qfr": qfr_full,
            "parent_full_rows": (ibz_plan["parent_full_rows"]
                                 if ibz_plan is not None else None),
            "mu_sharding": mu2, "n_mu": n_mu,
            "fit_degrees": dict(degrees),
            "gz_cols": {int(g): np.where(GS[2] == g)[0]
                        for g in np.unique(GS[2])}}


# ===========================================================================
# STAGE 2 — one global b26p LR fit on independent local centroid columns
# ===========================================================================
def _poly_spec(d):
    """[(a, b)] with a+b ≤ d, graded order."""
    return [(a, t - a) for t in range(d + 1) for a in range(t + 1)]


def _eval_basis_np(Kpar, spec, alpha):
    """Design matrix (n_samples, nb): (K_x/2α)^p (K_y/2α)^r, real."""
    s = 1.0 / (2.0 * alpha)
    x, y = Kpar[0] * s, Kpar[1] * s
    return np.stack([(x ** a) * (y ** b) if (a or b) else np.ones_like(x)
                     for a, b in spec], 1)


def lr_design_blocks(zx, prep, degrees=None):
    """Per-(G_z, q) weighted normal blocks of the LR fit:
        AtA[gz][q] = Φ^T diag(w) Φ     (nb, nb)   real basis
        AtY[gz][μ0,μ1][q] = Φ^T diag(w) Y[:,μ0:μ1]
    with Φ the in-plane design at the (q, G) samples of channel gz,
    w = v_LR(q+G), Y = Fch samples.  Channels with |gz| absent from
    ``degrees`` are model-zero (dropped).  Per-q blocks make LOO refits
    honest (target's samples excluded) at O(nb²) cost."""
    if degrees is None:
        degrees = prep.get("fit_degrees") or DEG_B26P
    qfr = prep.get("qfr", zx["qfr"])
    nq = int(qfr.shape[0])
    des = {"specs": {}, "AtA": {}, "AtY": {}, "alpha": prep["alpha"],
           "mu_sharding": prep["mu_sharding"], "n_mu": prep["n_mu"]}
    for g, cols in prep["gz_cols"].items():
        if abs(g) not in degrees:
            continue
        spec = _poly_spec(degrees[abs(g)])
        nb = len(spec)
        assert nb <= 0.6 * len(cols) * nq, f"gz={g}: basis under-determined"
        AtA = np.empty((nq, nb, nb))
        AtY = {key: np.empty((nq, nb, block.shape[-1]), dtype=np.complex128)
               for key, block in prep["Fch"].items()}
        for q in range(nq):
            qG = qfr[q][:, None] + prep["GS"][:, cols].astype(np.float64)
            Kpar = (zx["bvec"].T @ qG)[:2]
            Phi = _eval_basis_np(Kpar, spec, prep["alpha"])
            w = prep["W"][q][cols]
            Pw = Phi * w[:, None]
            AtA[q] = Phi.T @ Pw
            for key, block in prep['Fch'].items():
                AtY[key][q] = Pw.T @ block[q, cols]
        des["specs"][g] = spec
        des["AtA"][g] = AtA
        des["AtY"][g] = AtY
    ncoef = sum(len(s) for s in des["specs"].values())
    log.debug(f"  [fit] LR design: degrees {degrees} -> {ncoef} complex "
              f"coefficients per mu (global)")
    return des


def fit_lr_model(des, exclude=None):
    """STAGE 2 solve: one ridge-stabilised normal solve per G_z channel
    over all coarse q except ``exclude``. Returns per-channel maps from
    addressable μ intervals to coefficient blocks (nb, local_μ)."""
    nq = next(iter(des["AtA"].values())).shape[0]
    sel = [q for q in range(nq) if q != exclude]
    out = {}
    for g in des["specs"]:
        A = des["AtA"][g][sel].sum(0)
        scale = max(float(np.trace(A)) / max(int(A.shape[0]), 1), 1e-30)
        A = A + RIDGE * scale * np.eye(A.shape[0])
        solved = {}
        for key, block in des["AtY"][g].items():
            rhs = block[sel].sum(0)
            try:
                coef = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
            if not np.all(np.isfinite(coef)):
                raise ValueError(
                    f"GATE vq_interp_lr_singular: non-finite LR fit coefficients "
                    f"for channel gz={g} (trace={float(np.trace(A)):.3e})"
                )
            solved[key] = coef
        out[g] = solved
    return out


# ===========================================================================
# STAGE 3 — the ONE jitted evaluator at arbitrary target Q
# ===========================================================================
def stencil_r7(zx):
    """The campaign's in-plane truncated-R stencil: 7 shortest lattice
    vectors [i, j, 0] in the adot metric."""
    Rall = np.array([[i, j, 0] for i in range(-2, 4) for j in range(-2, 4)])
    d = np.sqrt(np.einsum("ri,ij,rj->r", Rall, zx["adot"], Rall))
    return Rall[np.argsort(d)][:7]


def stencil_pinv(q_train, Rset):
    """Q-INDEPENDENT part of the trigonometric stencil weights:
    pinv(F) with F_ji = e^{−2πi q_j·R_i}.  ``w(Q) = f0(Q) @ pinv(F)`` is
    then evaluated inside the jitted ``eval_vq`` — exact (delta) when Q is
    a training point and Rset resolves the grid."""
    F = np.exp(-2j * np.pi * (np.asarray(q_train) @ np.asarray(Rset).T))
    return np.linalg.pinv(F)


def pack_coeffs(des, coeffs):
    """Fitted b26p coefficients as a jit-friendly tuple, in the fixed
    channel order of ``des['specs']`` (dict order is stable per build)."""
    return tuple(_put_mu_tiles(coeffs[g], (len(des['specs'][g]), des['n_mu']),
                               des['mu_sharding']) for g in des['specs'])


_MBZ_DQ_CACHE: dict = {}
_MBZ_DQ_CACHE_MAX = 2


@jax.jit
def _mbz_draw_u(gidx, base_key):
    """``(local, 3)`` uniforms, one per GLOBAL slot index.

    The sharded sobol/threefry idiom: per-sample keys folded off one root
    key, so the draw for a given global slot is the same no matter which
    rank makes it.  MODULE-LEVEL and taking ``base_key`` as a runtime
    argument — the closure this replaced was rebuilt inside
    :func:`minibz_head_vlr` on every call, and JAX keys its trace cache on
    callable identity, so every target Q paid a fresh trace.
    """
    def one(i):
        return jax.random.uniform(jax.random.fold_in(base_key, i),
                                  (3,), dtype=jnp.float64)
    return jax.vmap(one)(gidx)


def _mbz_dq(bvec, kgrid, *, n_q, nsamples, qmc_reps, seed_offset, lo, chunk):
    """This rank's mini-BZ offsets ``δq`` for slab ``[lo, lo+chunk)`` — MEMOISED.

    ``chunk`` IS THE SAME ON EVERY RANK, and that is a cache-contract
    requirement.  It used to be ``hi - lo`` with ``lo = rank*n_kept//nranks``,
    i.e. a rank slab, and that extent is the SHAPE of two jits:
    :func:`_mbz_draw_u` traces at ``(hi-lo,) uint32`` and
    ``vcoul.wrap_points_to_voronoi`` at ``(hi-lo, 3) f64``.  ``n_kept =
    qmc_reps * n_q`` with ``n_q`` an adaptive per-Q clamp, so it does not
    divide the rank count in general, the slabs differed by one band across
    ranks, and each distinct extent was a separate compiled program with a
    separate persistent-cache key — held by some ranks and not others, which
    is the collective-compile deadlock precondition
    (FIX_multislice_cachekey.md §6.1, sibling 1).

    Now the extent is ``chunk = ceil(n_kept/nranks)`` everywhere and the
    caller masks the slots that ran past ``n_kept``.  Those surplus slots are
    ordinary further QMC draws — finite, in range, and simply not counted —
    so nothing here has to defend against them.

    ``lo`` IS DELIBERATELY NOT IN THE KEY.  It is ``rank * chunk``, and both
    of those are constant within a process, so within the only scope this
    dict has it is a function of ``chunk``.  Keeping it in the key would put
    the rank slab back into a cache key for no lookup that could ever
    benefit — a host memo is per-process and cross-rank sharing was never on
    offer.

    NOTHING here depends on the target Q.  The draws are indexed by global
    slot only; the Voronoi wrap and the ``randlims`` affine map are pure cell
    geometry.  Only the final ``_minibz_kernel_bare(shift_cart, dq, …)`` in
    :func:`minibz_head_vlr` sees Q at all.  Yet the whole construction used to
    be rebuilt per target Q, and it is expensive in exactly the way a Q loop
    cannot amortise: a ``(local, 3)`` threefry draw on device, a 63 MB
    device→host pull, a 2.6M-point host matmul, a device round trip through
    ``wrap_points_to_voronoi`` whose ``(N, 27, 3)`` candidate tensor is 1.7 GB
    at the production sample count, and a second 63 MB pull — measured
    **1.40 s per Q** at ``nsamples=2**18, qmc_reps=10`` on the MoS2 3×3 slab
    deck, independent of ``n_μ``.

    The key carries every input the arrays depend on, INCLUDING ``n_q`` and
    the (rank-invariant) chunk width, so a hit returns the array today's code
    would have built element for element and in the same order.  The
    reduction that consumes it is therefore **bit-identical**, not merely
    close — which is why the cache can be keyed rather than the samples
    re-derived by prefix slicing.

    Bounded to ``_MBZ_DQ_CACHE_MAX`` entries: ``dq`` is ``(chunk, 3)`` f64,
    63 MB per entry at the production sample count divided by the rank count.
    ``n_q`` is BGW's adaptive per-batch count and clamps to ``nsamples`` for
    every Q whose ``|Q+G*|`` is small enough (all 8 probed Q on the reference
    slab deck), so a Q path normally lives in a single entry.
    """
    from vcoul import minibz_frac_to_cart, wrap_points_to_voronoi
    key = (bvec.tobytes(), tuple(int(s) for s in kgrid), int(n_q),
           int(nsamples), int(qmc_reps), int(seed_offset), int(chunk))
    hit = _MBZ_DQ_CACHE.get(key)
    if hit is not None:
        return hit
    base_key = jax.random.PRNGKey(int(seed_offset))
    # ONE extent on every rank: the offset rides in as a VALUE, which is an
    # operand, while the count is the shape.  Same split as the canonical
    # ``jit__multi_slice`` fix (sizes static, offsets dynamic).
    slots = int(lo) + jnp.arange(int(chunk), dtype=jnp.uint32)
    rep = slots // np.uint32(n_q)                       # replicate batch
    loc = slots % np.uint32(n_q)                        # in-batch draw
    gidx = rep * np.uint32(int(nsamples)) + loc         # global draw index
    U = np.asarray(_mbz_draw_u(gidx, base_key), dtype=np.float64)
    # δq mapping THROUGH THE PUBLIC API, not a local re-spelling of it: all three
    # steps are ``vcoul.minibz``'s, which is what makes the convention
    # decidable in one place.  It is a convention with a history — the
    # transposed frac→cart spelling ``U @ bvec.T`` is NOT a fundamental domain
    # of the reciprocal lattice and shipped as a three-month bias in the 3D
    # body head (358bb0b), which is precisely why the service refuses to let
    # each caller write its own.  nmax=3 = BGW ncell.  Bit-identical to the
    # local spellings this replaces (measured over 200 random cells, both
    # helpers exactly equal in float64).
    # Wrap directly on the 2D Gauss-reduced mini-lattice B_mini = bvec / kgrid[:, None]
    # (Voronoi construction and anisotropic scaling do not commute on skewed/anisotropic
    # k-grids; 2D Gauss reduction ensures nmax=3 captures every Voronoi facet).
    nk_arr = np.asarray(kgrid, dtype=np.float64).reshape(3)
    b_mini = np.asarray(bvec, dtype=np.float64) / nk_arr[:, None]
    v1 = b_mini[0, :2].copy()
    v2 = b_mini[1, :2].copy()
    for _ in range(64):
        if float(np.dot(v2, v2)) < float(np.dot(v1, v1)):
            v1, v2 = v2, v1
        n1 = float(np.dot(v1, v1))
        if n1 <= 0.0:
            break
        mu_r = round(float(np.dot(v1, v2)) / n1)
        if mu_r == 0:
            break
        v2 = v2 - mu_r * v1
    b_wrap = np.array([
        [v1[0], v1[1], 0.0],
        [v2[0], v2[1], 0.0],
        [0.0, 0.0, max(1.0, float(np.linalg.norm(b_mini[2])))],
    ], dtype=np.float64)
    U_2d = np.column_stack((U[:, 0], U[:, 1], np.zeros(U.shape[0], dtype=np.float64)))
    randcart = minibz_frac_to_cart(U_2d, b_wrap)
    dq = np.array(wrap_points_to_voronoi(
        jnp.asarray(randcart), jnp.asarray(b_wrap), nmax=3), dtype=np.float64, copy=True)
    dq[:, 2] = 0.0                                       # 2D slab: qz = 0
    if len(_MBZ_DQ_CACHE) >= _MBZ_DQ_CACHE_MAX:
        _MBZ_DQ_CACHE.pop(next(iter(_MBZ_DQ_CACHE)))
    _MBZ_DQ_CACHE[key] = dq
    return dq


def minibz_head_vlr(zx, prep, Qfrac, *, alpha=None, nsamples=2**18,
                    qmc_reps=10, n_coarse=250_000, seed_offset=0, kgrid=None,
                    moment=False):
    """RANK-PARALLEL mini-BZ CELL AVERAGE of the LR-slab head at target Q.

    Returns ``(gstar, head_val)``, or ``(gstar, head_val, M_ab)`` when
    ``moment=True``:

      ``gstar``    = ``argmin_G |Q+G|²`` over the stored Miller superset
                     ``prep['GS']`` — the umklapp bringing Q nearest Γ.
      ``head_val`` = ``<v_LR(Q+G*)>_mBZ / celvol`` (real), in the SAME units
                     as ``eval_vq``'s stored ``v[gstar]`` point value, so the
                     evaluator injects it by a straight slot replacement.
      ``M_ab``     = ``<v_LR(q) q_a q_b>_mBZ / celvol`` (real symmetric 3x3,
                     ``moment=True`` only), on the SAME kept samples and with
                     ``q = Q+G*+δq`` the full Cartesian momentum.

    THE SCALAR IS THE WRONG MOMENT, AND ``M_ab`` IS THE RIGHT ONE.  The head
    the exchange kernel actually wants averaged is ``v(q)·|q·d|²``, not
    ``v(q)`` — the pair amplitude vanishes linearly at Γ and its square is
    what tames the pole.  Averaging ``v`` alone and evaluating the amplitude
    at the cell CENTRE keeps one direction out of the cell's whole
    distribution and weights the radius at the sample instead of by ``v``;
    the two errors are independent, one angular and one radial, so neither
    is fixable alone (``LT_HEAD_PROBLEM.md`` §2.2).  Because the dipole is a
    property of the transition and not of the integration variable, the true
    average factorises exactly onto ``conj(d_a) M_ab d_b``.  ``M_ab``
    therefore cannot be injected through ``eval_vq`` — that seam is a scalar
    under a square root — and is consumed instead as a rank-three term over
    the transition index (``bse_stack_matvec``'s ``head_tensor``).  The
    scalar return is kept because the pre-tensor arm is the object under
    repair and its baseline must not move.

    2D slab: pure in-plane adaptive MC (the head is a ``|Q|`` cusp, not a
    ``1/q²`` pole — no analytic sphere, BGW ``minibzaverage_2d``).  Only the
    LR channel is averaged; the SR body already carries ``v_SR(Q+G*)`` once
    (arbitrary_q_bse.md §16 no-double-count).  The winding ``e^{-i2θ}`` is
    untouched — it rides the phase-factored ζ̃ model in ``eval_vq``; this
    scalar supplies the magnitude only.

    ONE source of truth for the PHYSICS: the bare LR-slab kernel is
    :func:`vcoul._minibz_kernel_bare` (the same
    ``8π·f2d·e^{−K²/4α²}/|K|²`` GW's Coulomb head uses), the mini-BZ affine
    wrap is :func:`vcoul.wrap_points_to_voronoi` + the same
    ``randlims`` map as :func:`vcoul.minibz_voronoi_batches` (all through
    the service's public API since the 2026-08-07 replumb), and
    the inscribed-sphere / adaptive-``n_q`` rule matches
    :func:`vcoul.minibz_average` (``minibzaverage.f90:63-75``).

    RANK-PARALLELISM (this routine used to run the FULL serial host Sobol QMC
    redundantly on every process): the estimator is the mean of the bare
    kernel over ``qmc_reps`` replicate batches, each keeping its first
    ``n_q`` mini-BZ δq draws — equivalently a single mean over the
    ``reps·n_q`` kept samples, since ``n_q`` is the same for every rep.  Each
    kept sample carries a GLOBAL slot index whose randomness comes ONLY from
    that index, via ``jax.random.fold_in(PRNGKey(seed), gidx)`` (the sharded
    sobol/threefry idiom: per-sample keys folded off one root key, no
    per-rank reseeding).  Ranks own disjoint contiguous slabs of the
    kept-slot range and evaluate only their slab; the per-rank partial sums
    are all-reduced across processes (``process_allgather`` + sum).  Because
    the sample for a given global slot is identical no matter which rank
    draws it, the result is DETERMINISTIC and rank-count invariant (bit-equal
    up to float summation reorder ~1e-13), just ``1/nranks`` the work.

    ``kgrid`` overrides ``zx['kgrid']`` for the mini-BZ CELL SIZE — the
    ``kgrid_fine`` coarse→fine init passes the FINE k-grid here so the q=0
    exchange head is the (smaller) fine mini-BZ average, not the coarse one
    (the head magnitude scales with the mini-BZ cell area).  That init reaches
    this function only on the ``head_minibz_average`` OPT-IN arm; with the key
    off (the default) it carries the coarse q=0 tile through untouched and
    never calls here (bse_io._interpolate_bse_data_to_grid).  Default None uses
    the stored coarse grid (the exciton_bands Q-path convention, unchanged).
    """
    # The PUBLIC API is the true dependency; the ``gw.coulomb`` / ``gw.vcoul``
    # spellings of these are compat shims.  Everything Q-INDEPENDENT (the
    # draws, the Voronoi wrap, the mini-BZ affine) lives in :func:`_mbz_dq`.
    from vcoul import _minibz_kernel_bare, minibz_inscribed_sphere_r2
    if alpha is None:
        alpha = float(prep["alpha"])
    GS = np.asarray(prep["GS"], dtype=np.float64)          # (3, nG)
    bvec = np.asarray(zx["bvec"], dtype=np.float64)
    celvol = float(zx["celvol"])
    kgrid = (tuple(int(s) for s in zx["kgrid"]) if kgrid is None
             else tuple(int(s) for s in kgrid))
    Qf = np.asarray(Qfrac, dtype=np.float64)
    K = bvec.T @ (Qf[:, None] + GS)                        # (3, nG) cartesian Q+G
    K2 = np.sum(K * K, axis=0)
    gstar = int(np.argmin(K2))
    # The head magnitude is injected onto the LR column ``gstar`` by
    # ``eval_vq`` (``v = where(arange(nG)==gstar, head_val, v)``), and that
    # column's form factor is ``M[:, gstar]`` — which the b26p model leaves at
    # ZERO for any |G_z| it does not fit.  Landing the head on such a column
    # would multiply the cell-averaged magnitude by an identically-zero form
    # factor and drop it silently.  For a q_z=0 slab the argmin is always a
    # G_z=0 slot, so this cannot fire in scope; it fires if the caller leaves
    # that scope.  (Nothing checked this before.)
    # THE UMKLAPP CONSTRAINT (owner ruling 2026-08-10, docs/architecture/
    # decisions.md).  ``gstar`` is the head slot, and at a BZ boundary it is
    # NOT G=0 — it rolls onto a neighbouring reciprocal-lattice vector, which
    # is exactly why :func:`lr_fit_degrees` carries a hard two-shell floor.
    # The check now reads the criterion's own resolved set rather than
    # ``DEG_B26P``'s keys, so widening the criterion widens the guard with it.
    _fitdeg = prep.get("fit_degrees") or DEG_B26P
    if int(abs(GS[2, gstar])) not in _fitdeg:
        raise ValueError(
            f"mini-BZ head slot G*={GS[:, gstar].astype(int).tolist()} is in "
            f"the |G_z|={int(abs(GS[2, gstar]))} channel, which the b26p model "
            f"does not fit (fitted channels={sorted(_fitdeg)}).  Its form "
            f"factor is model-zero, so the head magnitude would be silently "
            f"dropped.  "
            f"Target Q={Qf.tolist()} is outside the slab pipeline's q_z=0 "
            f"scope.")
    shift_cart = K[:, gstar]                               # cartesian Q+G*
    len_shift2 = float(shift_cart @ shift_cart)
    q0sph2 = minibz_inscribed_sphere_r2(bvec, kgrid, is_2d=True)

    # BGW adaptive per-batch sample count (minibzaverage.f90:63-75); the 2D
    # slab head always takes this (non-analytic-sphere) branch.
    if len_shift2 > 1e-12:
        n_q = int(round(n_coarse * 4.0 * q0sph2 / len_shift2))
        n_q = max(1, min(n_q, int(nsamples)))
    else:
        n_q = int(nsamples)

    rank = int(jax.process_index())
    nranks = int(jax.process_count())
    n_kept = int(qmc_reps) * n_q
    # ONE CHUNK WIDTH FOR EVERY RANK — the cache contract.  The old bounds
    # were ``rank*n_kept//nranks`` … ``(rank+1)*n_kept//nranks``: a balanced
    # partition, but a RAGGED one, and the width is the traced shape of
    # ``_mbz_draw_u`` and ``wrap_points_to_voronoi``.  A uniform ceil-width
    # chunk covers exactly the same global slots [0, n_kept) exactly once
    # once the tail is masked, so no sample is gained or lost; what changes
    # is that every rank now compiles ONE program instead of one per slab
    # width, and the ranks past ``n_kept`` compile it too instead of
    # compiling nothing at all (FIX_multislice_cachekey.md §6.1, sibling 1).
    chunk = max(1, -(-n_kept // max(nranks, 1)))
    lo = rank * chunk
    # The mask, not a shorter array: slots at or past ``n_kept`` are drawn
    # and then not counted.  ``keep`` is all-False on a surplus rank, which
    # reproduces the old ``else:`` branch's zeros exactly — and reaches it
    # through the same compiles its peers did.
    keep = (lo + np.arange(chunk)) < n_kept

    # Q-INDEPENDENT and memoised: the draws, the Voronoi wrap and the
    # mini-BZ affine map are pure cell geometry indexed by global slot.
    # Only the kernel evaluation below sees Q.
    dq = _mbz_dq(bvec, kgrid, n_q=n_q, nsamples=nsamples,
                 qmc_reps=qmc_reps, seed_offset=seed_offset,
                 lo=lo, chunk=chunk)
    v, _ = _minibz_kernel_bare(shift_cart, dq, kind="slab_lr",
                               alpha=alpha, zc=float(np.pi / bvec[2, 2]))
    # Host-side masking: ``_minibz_kernel_bare`` is pure numpy, so dropping
    # the padded rows here costs no module and no shape.
    v = v[keep]
    dq = dq[keep]
    local_sum = float(np.sum(v))
    local_cnt = float(v.shape[0])
    if moment:
        K = shift_cart[None, :] + dq                         # (N, 3) momentum
        local_mom = (K * v[:, None]).T @ K                   # (3, 3)
    else:
        local_mom = np.zeros((3, 3))

    if nranks > 1:
        from jax.experimental import multihost_utils
        payload = np.concatenate(
            [np.asarray([local_sum, local_cnt], dtype=np.float64),
             local_mom.reshape(-1)]) if moment else \
            np.asarray([local_sum, local_cnt], dtype=np.float64)
        g = np.asarray(multihost_utils.process_allgather(payload, tiled=False))
        tot_sum = float(g[:, 0].sum())
        tot_cnt = float(g[:, 1].sum())
        tot_mom = g[:, 2:].sum(axis=0).reshape(3, 3) if moment \
            else np.zeros((3, 3))
    else:
        tot_sum, tot_cnt = local_sum, local_cnt
        tot_mom = local_mom
    head_bare = tot_sum / tot_cnt                            # mean over kept
    if moment:
        return gstar, head_bare / celvol, (tot_mom / tot_cnt) / celvol
    return gstar, head_bare / celvol


@lru_cache(maxsize=32)
def _eval_vq_kernel(
    mesh_xy: Mesh,
    n_mu: int,
    n_out: int,
    nG: int,
    specs_static: tuple,
    head_minibz_average: bool,
):
    """Module-cached JIT evaluator for :func:`make_eval_vq` (zero device arrays in cache)."""
    grid_mu = _ns(mesh_xy, P("x", "y"), (n_mu, n_mu), "eval_vq.V_SR(n_mu)")
    grid_out = _ns(mesh_xy, P("x", "y"), (n_out, n_out), "eval_vq.out(n_out)")
    row_x = _ns(mesh_xy, P("x", None), (n_mu, nG), "eval_vq.A_x")
    row_y = _ns(mesh_xy, P("y", None), (n_mu, nG), "eval_vq.A_y")

    def _phi(Kpar, spec, alpha_val):
        s = 1.0 / (2.0 * alpha_val)
        x, y = Kpar[0] * s, Kpar[1] * s
        return jnp.stack([(x ** a) * (y ** b) if (a or b) else jnp.ones_like(x)
                          for a, b in spec], 1)

    def _body(Qfrac, V_SRc_stack, pinvF, coeffs_tuple, head_val, gstar,
              GS, bvec, rmu, R7, cols_tuple, alpha_val, zc_val, celvol_val):
        # ── SR stencil:  w(Q) = e^{−2πi Q·R} pinv(F);  V_SR = Σ_j w_j V_SRc ──
        f0 = jnp.exp(-2j * jnp.pi * (Qfrac @ R7.T))          # (nR,)
        w = f0 @ pinvF                                        # (n_train,)
        V_SR = jnp.tensordot(w, V_SRc_stack, axes=(0, 0))     # (n_μ, n_μ) xy
        V_SR = jax.lax.with_sharding_constraint(V_SR, grid_mu)
        # ── LR model rebuild at K = Q+G (closed form, never interpolated) ──
        K = bvec.T @ (Qfrac[:, None] + GS)                    # (3, nG)
        M = jnp.zeros((n_mu, nG), dtype=jnp.complex128)
        for i, (_g, spec) in enumerate(specs_static):
            cols = cols_tuple[i]
            Phi = _phi(K[:2][:, cols], spec, alpha_val)       # (ncol, nb)
            M = M.at[:, cols].set((Phi @ coeffs_tuple[i]).T)
        K2 = jnp.sum(K * K, axis=0)
        zero = K2 < 1e-12                                     # q=0 G=0 slot only
        K2s = jnp.where(zero, 1.0, K2)
        f2d = 1.0 - jnp.exp(-zc_val * jnp.sqrt(K[0] ** 2 + K[1] ** 2)) \
            * jnp.cos(K[2] * zc_val)
        v = 8.0 * jnp.pi / K2s * f2d / celvol_val \
            * jnp.exp(-K2 / (4.0 * alpha_val ** 2))
        v = jnp.where(zero, 0.0, v)
        # mini-BZ head: replace the LR POINT value at G*=gstar with the
        # cell-averaged <v_LR(Q+G*)>_mBZ.  Sentinel gstar=-1 (off path) →
        # arange==-1 all-False → v unchanged, exact no-op (bit-identical).
        v = jnp.where(jnp.arange(nG) == gstar, head_val, v)
        qG = Qfrac[None, :] + GS.T                            # (nG, 3)
        zt = jnp.exp(-2j * jnp.pi * (rmu @ qG.T)) * M         # (n_μ, nG)
        A = zt * jnp.sqrt(v)[None, :]
        A_x = jax.lax.with_sharding_constraint(A, row_x)
        A_y = jax.lax.with_sharding_constraint(A, row_y)
        V = V_SR + jnp.conj(A_x) @ A_y.T
        V = jax.lax.with_sharding_constraint(V, grid_mu)
        if n_out > n_mu:
            V = jnp.pad(V, ((0, n_out - n_mu), (0, n_out - n_mu)))
        return jax.lax.with_sharding_constraint(V, grid_out)

    if head_minibz_average:
        @partial(jax.jit, out_shardings=grid_out)
        def _eval_mbz(Qfrac, V_SRc_stack, pinvF, coeffs_tuple, head_val, gstar,
                      GS, bvec, rmu, R7, cols_tuple, alpha_val, zc_val, celvol_val):
            return _body(Qfrac, V_SRc_stack, pinvF, coeffs_tuple,
                         head_val, gstar, GS, bvec, rmu, R7, cols_tuple,
                         alpha_val, zc_val, celvol_val)
        return _eval_mbz

    @partial(jax.jit, out_shardings=grid_out)
    def _eval_pt(Qfrac, V_SRc_stack, pinvF, coeffs_tuple,
                 GS, bvec, rmu, R7, cols_tuple, alpha_val, zc_val, celvol_val):
        return _body(Qfrac, V_SRc_stack, pinvF, coeffs_tuple,
                     jnp.asarray(0.0, dtype=jnp.float64),
                     jnp.asarray(-1, dtype=jnp.int32),
                     GS, bvec, rmu, R7, cols_tuple, alpha_val, zc_val, celvol_val)

    return _eval_pt


def make_eval_vq(zx, prep, des, mesh_xy: Mesh, n_rmu_pad: int | None = None,
                 head_minibz_average: bool = False):
    """Build the ONE jitted arbitrary-Q evaluator.

        eval_vq(Qfrac, V_SRc_stack, pinvF, coeffs_tuple) -> V(Q)          (default)
        eval_vq(Qfrac, V_SRc_stack, pinvF, coeffs_tuple, head_val, gstar) (mini-BZ)

    Q-DEPENDENT data enter as RUNTIME ARGUMENTS — target ``Qfrac``, the
    SR-tile stack (whose training subset a LOO caller may swap), the
    stencil pseudo-inverse ``pinvF`` (train-set-dependent), and the fitted
    coefficient tuple (model/LOO-dependent) — so one compile serves every
    Q on a path (per-q-recompile lesson).  Q-INDEPENDENT geometry (the
    Miller superset, per-G_z column indices, polynomial specs, bvec,
    centroid coordinates, the R stencil, slab-kernel constants) is passed
    as runtime arguments to the module-cached JIT so repeated calls to
    ``make_eval_vq`` reuse one compiled executable with zero device-array
    global caching.

    Per-element (module docstring, stage 3):
        w_j(Q)   = e^{−2πi Q·R} pinv(F)                       (nR7)
        V_SR(Q)  = Σ_j w_j V_SRc(q_j)                         (tile AXPYs)
        M_μ(K)   = Φ(K_∥) C[gz]           per exact G_z channel, K = Q+G
        A        = e^{−2πi(Q+G)·s_μ} M_μ √v_LR(Q+G)
        V(Q)     = V_SR + conj(A) A^T

    ``head_minibz_average`` (config ``head_minibz_average``): when True the
    evaluator takes two extra runtime args ``head_val`` (real
    ``<v_LR(Q+G*)>_mBZ / celvol`` from :func:`minibz_head_vlr`) and ``gstar``
    (the ``argmin_G|Q+G|`` slot), and REPLACES the LR channel's ``v[gstar]``
    POINT value with the mini-BZ CELL AVERAGE before building A.  Only the
    magnitude scalar changes: the phase-factored ζ̃ model ``zt`` (which
    carries the 2D winding ``e^{-i2θ}``) and the SR body ``V_SR`` (which
    carries ``v_SR(Q+G*)`` once) are UNTOUCHED — arbitrary_q_bse.md §16
    no-double-count.  Default False keeps the 4-arg point-value evaluator
    bit-identical (the shared body's injection is a ``jnp.where`` gated on a
    sentinel ``gstar=-1``, an exact no-op).

    Output: (n_out, n_out) tile, ``P('x','y')``, n_out = ``n_rmu_pad`` (the
    loader's padded extent; pad rows/cols zero) or the logical n_μ when
    ``n_rmu_pad`` is None.  NO solve, NO eigh, NO r_tot object.
    """
    n_mu = int(zx["n_mu"])
    n_out = int(n_rmu_pad) if n_rmu_pad is not None else n_mu
    assert n_out >= n_mu
    rep = NamedSharding(mesh_xy, P())
    GS_np = np.asarray(prep["GS"], dtype=np.float64)          # (3, nG)
    nG = int(GS_np.shape[1])
    GS = device_put_process_local(GS_np, rep)
    bvec = device_put_process_local(np.asarray(zx["bvec"], dtype=np.float64), rep)
    rmu_np = np.where(np.arange(n_mu)[:, None] < int(zx.get('n_mu_logical', n_mu)),
                      np.asarray(zx["rmu_frac"], dtype=np.float64), 0.0)
    rmu = device_put_process_local(rmu_np, rep)               # (n_μ, 3)
    R7 = device_put_process_local(np.asarray(stencil_r7(zx), dtype=np.float64), rep)
    alpha_val = device_put_process_local(np.asarray(float(prep["alpha"]), dtype=np.float64), rep)
    zc_val = device_put_process_local(np.asarray(float(np.pi / zx["bvec"][2, 2]), dtype=np.float64), rep)
    celvol_val = device_put_process_local(np.asarray(float(zx["celvol"]), dtype=np.float64), rep)
    specs_static = tuple((int(g), tuple(des["specs"][g])) for g in des["specs"])
    cols_tuple = tuple(
        device_put_process_local(np.asarray(prep["gz_cols"][g], dtype=np.int32), rep)
        for g in des["specs"]
    )
    kernel = _eval_vq_kernel(
        mesh_xy, n_mu, n_out, nG, specs_static, bool(head_minibz_average))
    bound_tail = (GS, bvec, rmu, R7, cols_tuple, alpha_val, zc_val, celvol_val)

    class _BoundEvalVq:
        """Callable wrapper forwarding ``__call__``/``.lower``/``.trace`` to cached JIT."""
        __slots__ = ("_kernel", "_tail", "_mbz")

        def __init__(self, k_fn, tail_args, mbz: bool):
            self._kernel = k_fn
            self._tail = tail_args
            self._mbz = mbz

        def _args(self, args):
            return (*args, *self._tail)

        def __call__(self, *args):
            return self._kernel(*self._args(args))

        def lower(self, *args):
            return self._kernel.lower(*self._args(args))

        def trace(self, *args):
            return self._kernel.trace(*self._args(args))

    return _BoundEvalVq(kernel, bound_tail, bool(head_minibz_average))


def build_vq_evaluator(restart_file, mesh_xy: Mesh, n_rmu_pad: int | None = None,
                       *, zeta_file=None, input_file=None, alpha=ALPHA, eps_tik=EPS_TIK,
                       eigh_backend="auto", head_minibz_average=False,
                       distrib_la_batched_route: str = "auto",
                       run_diagnostics=False, log_fn=log.debug, fit_ecut=None):
    """ONE arbitrary-Q exchange-tile model build (stages 1-3), packaged.

    This is the SINGLE orchestration of the ``vq_interp`` pipeline
    (``read_vq_payload`` → ``build_cq`` → gates → ``prepare_coarse`` →
    ``lr_design_blocks`` → ``fit_lr_model`` → nulls → ``make_eval_vq`` +
    stencil pieces).  BOTH the ``exciton_bands`` Q-path driver and the general
    BSE init's ``kgrid_fine`` coarse→fine densification (on its
    ``head_minibz_average`` opt-in arm only) call this — there is no second
    copy of the setup sequence.

    Returns a ``SimpleNamespace`` with every handle the per-Q evaluation needs:
        .zx, .prep, .des, .coeffs        geometry and local fit coefficients
        .eval_vq                         the ONE jitted evaluator (Q runtime arg)
        .pinvF                           stencil pseudo-inverse (Q-independent)
        .coeffs_packed                   jit-friendly coefficient tuple
        .head_minibz_average             whether eval_vq takes (head_val, gstar)

    ``zeta_file`` defaults to ``zeta_q.h5`` beside ``restart_file``.  ``eval_vq``
    at a target Q is then a single dispatch (see ``make_eval_vq`` /
    ``minibz_head_vlr``).
    """
    from types import SimpleNamespace
    # ``run_diagnostics`` (the reference battery run_gates / run_nulls) is a
    # debug opt-in: callers pass the deck's ``sigma_freq_debug_output``.  The
    # battery materializes replicated tensors that OOM for large centroid
    # counts (MoS2 8v+8c: a 56.58 GiB XHX; 1496 centroids on 16 GPU: 58 GB).
    # Off, the coarse fit still runs and the driver's physical on-grid
    # htransform gate still validates.
    # ``mesh_xy`` reaches the ζ reader so ``prepare_coarse``'s q-chunk
    # read is a per-rank SlabIO hyperslab rather than a whole-chunk host
    # read on every rank.  Passing ``zeta_file=None`` prefers embedded
    # ``zeta_vq_lr`` in ``restart_file`` and falls back to sibling ``zeta.h5``
    # / ``zeta_q.h5`` only for pre-1.0 bundles.
    zx = read_vq_payload(restart_file, zeta_file, mesh=mesh_xy,
                          log_fn=log_fn, input_file=input_file, require_slab=False,
                          require_full_bz_zeta=False,
                          include_interactions=run_diagnostics)
    # THE ONE SITE, moved here from the loader: this function is the b26p
    # model build, and the model is what is slab-only.  Still before anything
    # expensive — ``build_cq`` is the next line.
    assert_slab_scope(zx["bvec"], qfr=zx["qfr"], policy=zx.get("policy"),
                      source=restart_file)
    C_q = build_cq(zx, mesh_xy)
    if run_diagnostics:
        run_gates(zx, C_q)
    # The host mirrors exist for run_nulls / eval_vq_host only — same switch.
    prep = prepare_coarse(zx, C_q, mesh_xy, alpha=alpha, eps_tik=eps_tik,
                          eigh_backend=eigh_backend,
                          distrib_la_batched_route=distrib_la_batched_route,
                          keep_host_mirrors=run_diagnostics,
                          fit_ecut=fit_ecut)
    error = None
    try:
        des = lr_design_blocks(zx, prep)
        coeffs = fit_lr_model(des)
    except Exception as exc:
        error = exc
    agree_io_error(error, path=restart_file, stage='vq_interp.local_polynomial_fit')
    if run_diagnostics:
        run_nulls(zx, prep, des, coeffs)
    eval_vq = make_eval_vq(zx, prep, des, mesh_xy, n_rmu_pad,
                           head_minibz_average=head_minibz_average)
    pinvF = jnp.asarray(stencil_pinv(prep.get("qfr", zx["qfr"]), stencil_r7(zx)))
    coeffs_packed = pack_coeffs(des, coeffs)
    if not run_diagnostics:
        # These local fit inputs are dead once the runtime coefficient tuple exists.
        del prep['Fch'], des['AtY']
    return SimpleNamespace(
        zx=zx, prep=prep, des=des, coeffs=coeffs, eval_vq=eval_vq,
        pinvF=pinvF, coeffs_packed=coeffs_packed,
        head_minibz_average=head_minibz_average)


# ===========================================================================
# nulls (must hold at machine level before any accuracy number is read)
# ===========================================================================
@lru_cache(maxsize=4)
def _run_nulls_rebuild_kernel():
    """Module-cached JIT chunk verifier for :func:`run_nulls`."""
    @jax.jit
    def _rebuild_chunk(ZG_b, v_b, S_b, Fch_b, W_b, qfr_b, GS_f, rmu):
        A_lr = ZG_b * jnp.sqrt(v_b)[:, None, :]
        VLR = jnp.einsum("bmg,bng->bmn", jnp.conj(A_lr), A_lr)
        Sc = jnp.conj(S_b)
        VLRc = Sc @ VLR @ Sc
        qG = qfr_b[:, None, :] + GS_f[None, :, :]
        zt = jnp.exp(-2j * jnp.pi
                     * jnp.einsum("mi,bgi->bmg", rmu, qG)) * Fch_b
        A = zt * jnp.sqrt(W_b)[:, None, :]
        V = jnp.einsum("bmg,bng->bmn", jnp.conj(A), A)
        d = (V - VLRc).reshape(V.shape[0], -1)
        return (jnp.linalg.norm(d, axis=1)
                / jnp.linalg.norm(VLRc.reshape(VLRc.shape[0], -1), axis=1))

    return _rebuild_chunk


def run_nulls(zx, prep, des, coeffs):
    qfr_fit = prep.get("qfr", zx["qfr"])
    nq_fit = int(qfr_fit.shape[0])
    _diagnostic_host_bound('run_nulls',
        64*nq_fit*int(zx['n_mu'])**2
        + 32*nq_fit*int(zx['n_mu'])*int(prep['GS'].shape[1])
        + 32*min(48, int(zx['nq']))*int(zx['n_mu'])*int(zx['ngkmax']))
    # The production fit owns local μ columns. Only this bounded reference
    # materializes the global form factors used by the literal null equations.
    shape = (nq_fit, int(prep['GS'].shape[1]), int(zx['n_mu']))
    form_factors = _to_host(_put_mu_tiles(prep['Fch'], shape,
        NamedSharding(des['mu_sharding'].mesh, P(None, None, ('x', 'y'))))).transpose(0, 2, 1)
    ok = True

    def log(k, v, tol):
        nonlocal ok
        flag = "  OK" if v <= tol else "  ** FAIL **"
        if v > tol:
            ok = False
        _LOGGER.debug(f"    [null] {k:<44s} {v:.3e}{flag}")

    # exact-stencil reproduction: with the FULL R lattice the trig weights
    # are a delta, so "interpolating" to a training point returns its data
    kg = zx["kgrid"]
    Rfull = np.array([[i - kg[0] // 2, j - kg[1] // 2, 0]
                      for i in range(kg[0]) for j in range(kg[1])])
    q0 = 1
    F = np.exp(-2j * np.pi * (qfr_fit @ Rfull.T))
    f0 = np.exp(-2j * np.pi * (qfr_fit[q0] @ Rfull.T))
    w = f0 @ np.linalg.pinv(F)
    log("exact_stencil_VSRc_train_point",
        relF(np.tensordot(w, prep["V_SRc_np"], axes=(0, 0)),
             prep["V_SRc_np"][q0]), 1e-9)
    log("exact_stencil_Fch_train_point",
        relF(np.tensordot(w, form_factors, axes=(0, 0)), form_factors[q0]),
        1e-9)
    # own F rebuild == cleaned LR tile (channel machinery consistency;
    # bounded by the out-of-sphere zero-fill)
    rr = []
    # own F rebuild vs Sc·V_LR·Sc, batched on device in q chunks (same
    # per-q arithmetic as the host loop it replaces; 6.9 s → ~1 s at 12×12)
    v_lr_all = v_sphere_padded(zx, kind="slab_lr", alpha=prep["alpha"])
    GS_f = jnp.asarray(prep["GS"].T.astype(np.float64))
    rmu = jnp.asarray(zx["rmu_frac"])
    _rebuild_chunk = _run_nulls_rebuild_kernel()

    full_idx = (prep.get("parent_full_rows")
                if int(zx["nq"]) < nq_fit and prep.get("parent_full_rows") is not None
                else np.arange(int(zx["nq"]), dtype=np.int32))
    for q0 in range(0, zx["nq"], 48):
        sl = slice(q0, min(q0 + 48, zx["nq"]))
        fsl = full_idx[sl]
        rr.extend(np.asarray(jax.device_get(_rebuild_chunk(
            jnp.asarray(zx["ZG"][sl]), jnp.asarray(v_lr_all[sl]),
            jnp.asarray(prep["S"][fsl]), jnp.asarray(form_factors[fsl]),
            jnp.asarray(prep["W"][fsl]), jnp.asarray(zx["qfr"][sl]),
            GS_f, rmu))))
    log("F_own_rebuild_vs_cleaned_LR_tile_max", float(np.max(rr)), 1e-6)
    assert ok, "vq_interp null battery FAILED — stop"


# ===========================================================================
# Per-Q ζ REFIT — the compute-don't-interpolate ground truth (§2d / §11.4)
# ===========================================================================
# The production default V_Q source: redo the ISDF fit AT the target
# momentum from htransform-reconstructed full-r wavefunctions.  This is the
# off-grid ground truth the interpolation program has been missing — every
# off-grid accuracy number quoted for eval_vq is scored against THIS.
#
# Per-element (fit conventions == the GW producer, gated by the on-grid
# null refit-vs-stored below):
#     ρ̃_kmn(r) = Σ_s conj(u^{ht}_{m, wrap(k−q), s}(r)) u_{n, k, s}(r)
#         (cell-periodic u at wrapped labels — torus convention, both legs;
#          m-leg from htransform: u_m(r_chunk) =
#              Σ_α c_{m,wrap(k−q)}[α] B_α(r_chunk))
#     C_Q[μν] = Σ_{k,mn} conj(ρ̃(r_μ)) ρ̃(r_ν)
#     Z_Q[μr] = Σ_{k,mn} conj(ρ̃(r_μ)) ρ̃(r)
#     ζ̃_Q    = C_Q⁺ Z_Q                                (THE PRODUCER'S SOLVE:
#               isdf.core.solve_zeta_charge_dense at the charge_zeta_solve
#               and zeta_rcond THIS BUNDLE'S ζ was fitted with, read from
#               its own isdf_header/fit_provenance — see _zeta_solve_of)
#     ζ̃_Q(G) = Σ_rchunk FFT_r[ζ̃_Q(r_chunk)] on
#               |bᵀ(q+G)|² ≤ cutoff (canonical G-flat accumulator)
#     V_Q    = Σ_G conj(ζ̃(G)) v(q+G) ζ̃(G)
#
# Scale note: this remains a fit-scale GEMM chain per Q, but its live spatial
# state is one r slab: bounded ζ-window ψ, selected-state B rows, Z and ζ.
# The only all-r result is already compressed to the physical G sphere and
# μ-sharded over all P.

def read_zeta_fit_provenance(zeta_file: str | None) -> dict | None:
    """The producer's ζ-fit stamp off ``zeta.h5``/``zeta_q.h5`` or ``interactions.h5``; ``None`` if absent.

    Checks ``isdf_header/fit_provenance`` (legacy/standalone zeta file) first,
    then ``zeta_fit_provenance`` embedded in ``tmp/interactions.h5``.
    """
    import json

    if not zeta_file:
        return None
    from file_io.restart_bundle import (
        read_recorded_isdf_header,
        read_zeta_fit_provenance_from_bundle,
    )
    try:
        prov = read_recorded_isdf_header(zeta_file).fit_provenance
    except (OSError, KeyError, ValueError):
        prov = None
    if prov:
        try:
            out = json.loads(prov)
        except ValueError:
            out = None
        if isinstance(out, dict):
            return out
    try:
        out_b = read_zeta_fit_provenance_from_bundle(zeta_file)
    except (OSError, KeyError, ValueError):
        return None
    return out_b if isinstance(out_b, dict) else None


def _zeta_solve_of(prov: dict, zeta_file: str) -> tuple[str, float]:
    """``(charge_zeta_solve, zeta_rcond)`` of the fit on disk.

    The two values ``isdf.core.solve_zeta_charge_dense`` needs to redo the
    producer's ζ solve.  ``zeta_rcond`` is stored as the provenance's own
    string (``repr(value)``; older stamps may hold the raw string of the retired
    env twin), so it parses as a float either way and it is the value the fit
    used, which is the whole point of reading it here instead of off the input file.
    """
    kind = str(prov.get("charge_zeta_solve", "")).strip().lower()
    if kind == "cholesky":
        raise SystemExit(f"exciton_bands --vq-mode=refit: {zeta_file} records charge_zeta_solve='cholesky', a charge solve retired on 2026-09-25; refit ζ with the rank-truncated solve.")
    if kind != "rank_truncate":
        raise SystemExit(
            f"exciton_bands --vq-mode=refit: {zeta_file} records "
            f"charge_zeta_solve={prov.get('charge_zeta_solve')!r}, which is "
            f"not a charge-channel ζ solve this refit can reproduce.  The "
            f"refit must run the SAME solve the producer ran; it will not "
            f"guess one.")
    try:
        rcond = float(prov["zeta_rcond"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(
            f"exciton_bands --vq-mode=refit: {zeta_file}'s fit_provenance "
            f"does not carry a parseable zeta_rcond "
            f"({prov.get('zeta_rcond')!r}).  That is the conditioning knob "
            f"ζ was fitted under and the refit reproduces it exactly; it has "
            f"no default for it."
        ) from exc
    return kind, rcond


def _zeta_fit_window_of(prov: dict) -> tuple[int, int] | None:
    """The ABSOLUTE band window ζ was fitted on, or ``None`` when the two
    halves of the pair density do not share one.

    The producer fits ``ρ_mn`` with m from its left range and n from its
    right range — ``(b0, b3)`` and ``(b0, b4)`` on a stock deck (``(b1, b4)``
    on the right before 2026-09-26).  Schema 2
    names the logical ranges explicitly; schema 1 carries the historical
    storage ranges.  This reader may reproduce either completed artifact,
    but the GW reuse validator never treats a schema-1 storage endpoint as
    proof of a schema-2 logical endpoint.
    The refit fits a SYMMETRIC window (one band axis, both legs), so it can
    only reproduce ζ when those two ranges coincide; when they do not, this
    returns ``None`` and the caller keeps the historical behaviour of fitting
    the whole stored band axis.  On every deck the tile null has ever passed
    on, ``nval == nelec`` and ``ncond == nband − nelec`` make them coincide.
    """
    schema = int(prov.get("schema", 1))
    left_key = ("band_range_left_logical" if schema >= 2
                else "band_range_left")
    right_key = ("band_range_right_logical" if schema >= 2
                 else "band_range_right")
    try:
        bl = [int(v) for v in prov[left_key]]
        br = [int(v) for v in prov[right_key]]
    except (KeyError, TypeError, ValueError):
        return None
    return (bl[0], bl[1]) if bl == br else None


def refit_window_view(zx, band_range, log_fn=log.debug,
                      degeneracy_mode: str = "strict",
                      degeneracy_tol_ry: float | None = None,
                      window_mode: str = "bse"):
    """A band-axis VIEW of ``zx`` on a SUB-WINDOW of the stored band axis.

    THE REFIT DOES NOT HAVE TO FIT THE WHOLE ζ-FIT WINDOW.  ``refit_vq``
    re-fits ζ at the target q from the pair densities of whatever band window
    it is handed; the ζ-fit window is the window that reproduces the
    producer's ζ, and therefore the producer's stored ``V_qmunu`` tiles, but
    it is not the only *legal* window.  For an exciton band structure the
    object being built is a BSE-window object — the exchange kernel contracts
    BSE-window (c, v) pairs and nothing else — so a ζ' fitted on the BSE
    window (plus the htransform's conduction guard bands, which is exactly
    what the deck's ``nval``/``ncond`` name) carries every pair density the
    kernel will ever ask it for.

    WHY THIS EXISTS AT ALL: the Galerkin rank bound.  ``build_fH_R`` needs the
    parent ISDF basis to span ``nk·nb``, i.e. ``n_μ,parent · n_s ≥ nk · nb``.
    On the Si 4×4×4 / 960-centroid lineage that is 1920 ≥ 64·nb, so the ζ-fit
    window (nb = 60, bound 3840) is unreachable and a 20-band window
    (bound 1280) is comfortable.  The window that makes the refit reproduce
    the stored tiles is exactly the window that breaks its htransform leg —
    see ``tests/known_failures/2026-08-10-exciton-bands-offgrid-Q-is-slab-only.md``.

    WHAT IT COSTS, AND WHERE THAT IS PAID.  ζ' ≠ ζ, so the refit will NOT
    reproduce the stored ``V_qmunu`` tiles and :func:`refit_ongrid_null` — a
    TILE-level identity — is not the gate for this mode and must not be run
    with a widened tolerance to make it pass.  The gate moves up one level, to
    the contracted object: on-grid BSE eigenvalues through the refit route
    against the same eigenvalues through the stored tiles.  ``exciton_bands``
    owns that gate because the contraction is its.

    ``band_range`` is the deck's ABSOLUTE band range ``(b_lo, b_hi)`` — the
    same ``(nelec − nval, nelec + ncond)`` ``initialize_wfns`` used.  It is
    located inside the ζ-fit window through the restart's own ``band_window``
    stamp (``tagged_arrays``' five canonical edges), never by assuming the two
    windows share an origin.

    Both edges of the sub-window are degeneracy-checked at
    ``degeneracy_mode`` (default ``strict``): a refit window that cuts a
    Kramers pair fits ζ' on half a multiplet, which is not a subspace of
    anything.  Edges that coincide with the ζ-fit window's own edges are
    boundaries of the calculation, not cuts, and are skipped by
    :func:`common.band_degeneracy.check_band_window` itself.

    ``window_mode`` LABELS the slice, and only the label: the arithmetic is
    the same either way.  ``"bse"`` is the narrowing above — ζ' ≠ ζ, tile null
    off, contracted gate on.  ``"zeta"`` is the OTHER caller (2026-08-11): on a
    bundle whose deck decoupled ``zeta_nband`` from ``nband``, the producer's ζ
    was fitted on a STRICT SUB-WINDOW of the ``stored charge faces`` band axis, so
    reaching the producer's own window is itself a slice — and there the tile
    null is exactly the right gate and stays armed.  Passing the wrong label
    would print the wrong certification story next to a correct number, which
    is the failure mode this argument exists to prevent.
    """
    from common.band_degeneracy import DEGENERACY_TOL_RY, check_band_window

    if window_mode not in ("zeta", "bse"):
        raise SystemExit(
            f"refit_window_view: window_mode={window_mode!r} is not 'zeta' "
            f"or 'bse'.")
    b_lo, b_hi = int(band_range[0]), int(band_range[1])
    if zx.get("band_window") is None:
        raise SystemExit(
            f"exciton_bands --refit-window={window_mode}: {zx.get('restart_file')} "
            f"carries no ``band_window`` stamp, so the deck's absolute band "
            f"range ({b_lo}, {b_hi}) cannot be located inside the stored "
            f"stored charge faces's {zx['nb']}-band ζ-fit window.  Without that offset "
            f"the band axis would be sliced from an assumed origin and the "
            f"refit would fit ζ' on the wrong bands — silently, since every "
            f"shape still matches.  The stamp is written by "
            f"tagged_arrays.write_restart_state_to_h5; re-run the GW to get a "
            f"bundle that carries one, or run --refit-window=zeta.")
    bw = [int(v) for v in np.asarray(zx["band_window"]).ravel()]
    z_lo, z_hi = bw[0], bw[4]
    if (z_hi - z_lo) != int(zx["nb"]):
        raise SystemExit(
            f"exciton_bands --refit-window={window_mode}: the restart's band_window "
            f"stamp {tuple(bw)} spans {z_hi - z_lo} bands but stored charge faces "
            f"carries nb={zx['nb']}.  The stamp and the tensor disagree about "
            f"the window they were written under, so no slice of the band "
            f"axis can be trusted.")
    if not (z_lo <= b_lo < b_hi <= z_hi):
        raise SystemExit(
            f"exciton_bands --refit-window={window_mode}: the deck's band window "
            f"[{b_lo}, {b_hi}) is not contained in the bundle's ζ-fit window "
            f"[{z_lo}, {z_hi}).  The refit fits ζ' from the STORED "
            f"stored charge faces, so it can only narrow that window, never reach "
            f"outside it.  Lower the deck's nval/ncond into the stored range.")
    lo, hi = b_lo - z_lo, b_hi - z_lo
    if (hi - lo) == int(zx["nb"]):
        return zx                       # identity slice: the ζ-fit window
    # Degeneracy on the REFIT window's own edges.  ``enk`` is (nk, nb_ζ) Ry in
    # the ζ-fit window's indexing, which is the indexing ``lo``/``hi`` are in.
    check_band_window(
        np.asarray(zx["enk"]), lo, hi,
        tol_ry=(DEGENERACY_TOL_RY if degeneracy_tol_ry is None
                else float(degeneracy_tol_ry)),
        mode=degeneracy_mode,
        where="exciton_bands refit zeta-fit window", log=log_fn)
    zw = dict(zx)
    zw["psi"] = zx["psi"][:, lo:hi]
    zw["enk"] = np.asarray(zx["enk"])[:, lo:hi]
    zw["nb"] = hi - lo
    zw["_refit_window_abs"] = (b_lo, b_hi)
    _shape = (f"ζ' is re-fitted on absolute bands [{b_lo}, {b_hi}) "
              f"({hi - lo} of stored charge faces's {zx['nb']}), so the Galerkin rank "
              f"bound is nk·nb = {zx['nk']}·{hi - lo} = "
              f"{zx['nk'] * (hi - lo)} instead of {zx['nk'] * zx['nb']}.")
    if window_mode == "bse":
        log_fn(f"  [refit] BSE-WINDOW refit: {_shape}  ζ' is NOT the "
               f"producer's ζ and the stored V_qmunu tiles will NOT come "
               f"back — the certification is the contracted on-grid "
               f"eigenvalue gate in exciton_bands, not the tile null.")
    else:
        log_fn(f"  [refit] ζ-FIT-WINDOW refit on a DECOUPLED bundle: "
               f"{_shape}  That window IS the producer's own "
               f"(zeta_nband < nband, read from the ζ file's "
               f"fit_provenance), so ζ' is the producer's ζ and the tile "
               f"null stays armed as the gate.")
    return zw


#: Guard bands the refit's fH window carries ABOVE the ζ-fit window, by
#: default.  Four, from measurement rather than taste: on both probed parents
#: of ``tests/known_failures/2026-08-11-fifth-wall-is-the-f-transform-\
#: shoulder.md`` §2 the bands whose ``min_k |f|/max|f|`` reaches exactly zero
#: are the top FOUR (dp2628n20, nb 20) and the top TWO (p2628n52, nb 52), and
#: the first band that never gets closer to zero than ~4e-4 of max|f| is four
#: below the edge on the wider one.  Same number the ``exciton_bands``
#: guard-band warning has used since the Si degeneracy root-cause, and for a
#: related reason.
REFIT_N_GUARD_DEFAULT = 4
REFIT_R_CHUNK_MAX = 2048


def _cap_refit_r_chunk(r_chunk: int, n_rtot: int, nk: int, nb: int,
                       n_band: int, room_bytes: float) -> int:
    """Cap ``refit_r_chunk`` from live device room so replicated ``rho(k,m,n,r)`` fits <= 10% room."""
    from lxkit import memory
    from runtime.tiles import tile_units
    r_req = max(1, min(int(r_chunk), REFIT_R_CHUNK_MAX, max(1, int(n_rtot))))
    if not isinstance(room_bytes, (int, float, np.integer, np.floating)) or float(room_bytes) <= 0.0:
        return r_req
    cap = memory.room_cap_bytes(0.10, floor=1, ceil=1 << 50, room_bytes=room_bytes, snap=True)
    rho_per_r = max(1, int(nk) * int(nb) * max(1, int(n_band)) * 16)
    return tile_units(rho_per_r, r_req, cap_bytes=cap)


def refit_prepare(input_file: str, mesh_xy: Mesh, zx, log_fn=log.debug,
                  r_chunk: int = 2048, policy=None, keep_idx=None,
                  window_mode: str = "zeta",
                  degeneracy_mode: str = "strict",
                  degeneracy_tol_ry: float | None = None,
                  n_guard: int | None = None,
                  room_bytes: int | None = None):
    """One-time refit state: htransform handles + compact α-basis factor.

    THE TWO-WINDOW CONTRACT.  There are two windows here and they are not the
    same window:

      * the **ζ-fit window** — the producer's, exactly.  ζ' is re-fitted at
        the target Q from the pair densities of THIS window and no other, or
        it is not the producer's ζ and ``refit_ongrid_null`` (correctly)
        refuses it.  ``zx_fit`` carries it; ``refit_vq`` fits in it.
      * the **fH window** — the ζ window PLUS ``n_guard`` bands above it.
        ``ctilde``, ``B_at_mu``, ``enk_sigma`` and ``rank`` all
        live here.

    WHY THEY MUST DIFFER.  ``f(ε)`` is identically zero for ε ≥ ``shift`` and
    the htransform sets ``shift = max_k ε[nb−1]`` — the top band of its OWN
    window.  Pinning the fH window to the ζ window therefore asks
    ``compute_wfns_fi`` for precisely the bands ``fH`` cannot represent: the
    top band vanishes at the k that defines the shift, and ``f`` vanishes to
    second order approaching it, so a whole SHOULDER of bands below the top
    carries a per-cent or less of fH's weight and ``eigh`` fills those slots
    out of fH's null space.  Measured (``2026-08-11-fifth-wall-is-the-f-\
    transform-shoulder.md``): four bands exactly zeroed at three k each on
    ``dp2628n20``, α-space overlap ‖O[m,:]‖ collapsing to 0.23…0.27, and an
    on-grid tile null of 1.267/1.409 against a 5.0e-02 bracket — while the
    representation itself measured 8.9e-15 orthonormality and a 4.3e-15
    Galerkin residual.  The representation was never the defect; the REQUEST
    was.

    WHAT IT COSTS.  The Galerkin capacity bound tightens from ``nk·nb_ζ`` to
    ``nk·(nb_ζ + n_guard) ≤ n_μ·n_s``, and the deck has to be able to LOAD the
    guards (``initialize_wfns`` raises ``nband`` for them and refuses when the
    WFN has no such bands — a guard band past the file arrives as exact zeros
    and nothing downstream would say so).  ``n_guard=0`` restores the
    zero-guard configuration exactly, and is the red twin: it must fail the
    tile null loudly.

    Returns ``rst`` dict:
      zx_fit   the band-axis view of ``zx`` the refit actually fits in — the
          bundle itself under ``window_mode="zeta"``, a sub-window view under
          ``"bse"`` (:func:`refit_window_view`).  EVERY later ``refit_vq``
          call must be handed this, not the caller's ``zx``.
      ctilde, B_at_mu, enk_sigma, kgrid_co — htransform setup on the WIDE
          (fH) window: ``nb_wide = zx_fit["nb"] + n_guard``
      basis     selected indices, physical rank and triangular factor for the
          WIDE window; :func:`isdf.galerkin.iter_galerkin_rchunks` evaluates
          B(r_chunk) on demand in that gauge.
      psi_source  the canonical G-flat WFN store for the WIDE window.  It
          yields only a bounded r slab; ζ-window ψ is retained for the pair
          density while guard rows participate only in B(r_chunk).
      n_guard, nb_wide, window_abs (ζ), window_abs_fh (wide) — the contract,
          recorded so a reader of ``rst`` never has to infer which is which
      r_chunk_ranges, galerkin_rel — bounded schedule + full-r residual
          receipt (NaN: not measured for the nodal basis); no full-grid Psi/B/Z/zeta is retained.
      zeta_solve  ``(charge_zeta_solve, zeta_rcond)`` of the fit
          on disk — read from the ζ file's own ``isdf_header/fit_provenance``
          and NOT from the deck.  ``refit_vq`` refuses without it.
    """
    # ARGUMENT VALIDATION FIRST — it costs nothing, it needs no file to be
    # readable, and it runs BEFORE the fh_interp import below.
    n_guard = REFIT_N_GUARD_DEFAULT if n_guard is None else int(n_guard)
    if n_guard < 0:
        raise SystemExit(
            f"refit_prepare: n_guard={n_guard} is negative.  Guard bands sit "
            f"ABOVE the ζ-fit window; 0 is the zero-guard configuration the "
            f"f-shoulder row convicts, and there is nothing below it.")

    from gw.gw_config import read_lorrax_input
    from bandstructure.fh_interp import initialize_wfns
    from common.psi_G_store import build_psi_G_store
    from common.wfn_layout import band_sphere_spec
    # THE ζ SOLVE, BEFORE ANYTHING EXPENSIVE.  A refit whose solve does not
    # match the producer's cannot reproduce the producer's tiles no matter how
    # good its ψ representation is (five parents, §4 of
    # tests/known_failures/2026-08-11-narrowed-zeta-window-clears-fh-and-the-\
    # tile-null-still-refuses.md), so the fit stamp is read first and the run
    # refuses here rather than after the htransform.
    from file_io.restart_bundle import read_zeta_fit_provenance_from_bundle

    _prov = zx.get("zeta_fit_provenance")
    _prov_src = zx.get("restart_file") or zx.get("zeta_file") or "<restart_bundle>"
    if _prov is None and zx.get("restart_file"):
        _prov = read_zeta_fit_provenance_from_bundle(zx["restart_file"], mesh=mesh_xy)
        if _prov is not None:
            _prov_src = zx["restart_file"]
    if _prov is None and zx.get("zeta_file"):
        _prov = read_zeta_fit_provenance(zx["zeta_file"])
        _prov_src = zx["zeta_file"]
    if _prov is None:
        raise SystemExit(
            f"exciton_bands --vq-mode=refit: {_prov_src} carries no "
            f"``zeta_fit_provenance`` / ``isdf_header/fit_provenance``, so the ζ solve it was fitted "
            f"with — charge_zeta_solve, zeta_rcond — is unknown. "
            f"The refit re-solves the SAME system at the target Q and must "
            f"use the SAME solve: a plain ridged Cholesky keeps the near-null "
            f"directions the producer's rank truncation discarded and V_Q is "
            f"quadratic in them.  The stamp is written by gw.gw_init after "
            f"the fit completes; re-run the ζ fit to get a stamped file, or "
            f"use --vq-mode=ongrid, which needs no refit.")
    _zeta_solve = _zeta_solve_of(_prov, _prov_src)
    log_fn(f"  [refit] ζ solve = THE PRODUCER'S: {_zeta_solve[0]} at "
           f"zeta_rcond={_zeta_solve[1]:.3e} "
           f"(read from {os.path.basename(str(_prov_src))} "
           f"fit_provenance, not from the deck)")
    params = read_lorrax_input(input_file)
    (wfn, sym, meta, _, basis, enk_sigma) = initialize_wfns(
        input_file, params, log_fn, mesh_xy=mesh_xy,
        n_guard_bands=n_guard, centroid_subset_idx=keep_idx,
        basis_path="auto", k_storage="ibz")
    ctilde, B_at_mu = basis.ctilde, basis.basis_at_nodes
    nk, nb_wide, rank = (int(basis.nk_full), int(ctilde.shape[1]),
                         int(ctilde.shape[2]))
    # ``nb`` is, everywhere below and in every ``refit_vq`` call, the ζ-FIT
    # window's band count — the window ζ' is fitted on and the window the
    # pair densities live in.  ``nb_wide`` is fH's.  They differ by exactly
    # the guards, and conflating them is the defect this contract fixes.
    nb = nb_wide - n_guard
    ns = int(B_at_mu.shape[1])
    # On a downfolded bundle ``initialize_wfns`` evaluates the one nodal
    # basis directly at ``keep_idx``.  B_at_mu is therefore born in the child
    # mu basis; no parent-width intermediate or after-the-fact slice exists.
    assert nk == zx["nk"] and ns == zx["ns"], \
        (f"htransform window (nk={nk}, ns={ns}) != zeta-fit window "
         f"(nk={zx['nk']}, ns={zx['ns']})")
    # The deck's ABSOLUTE band range — the ζ-FIT window, which is what the
    # deck's nval/ncond name and what ``zx`` carries.  ``initialize_wfns``
    # built ``ctilde`` over ``band_range_fh``, which is this plus the guards.
    nelec = int(wfn.nelec)
    band_range = (nelec - int(params["nval"]), nelec + int(params["ncond"]))
    band_range_fh = (band_range[0], band_range[1] + n_guard)
    if window_mode not in ("zeta", "bse"):
        raise SystemExit(
            f"refit_prepare: window_mode={window_mode!r} is not 'zeta' or "
            f"'bse'.")
    if window_mode == "bse":
        # ζ' on the deck's (narrower) window; the tile null does not apply and
        # the driver's contracted eigenvalue gate is the certification.
        zx = refit_window_view(zx, band_range, log_fn=log_fn,
                               degeneracy_mode=degeneracy_mode,
                               degeneracy_tol_ry=degeneracy_tol_ry,
                               window_mode="bse")
    else:
        # THE ζ-FIT WINDOW IS WHAT THE PRODUCER'S STAMP SAYS IT IS, not what
        # stored charge faces's extent says.  Those were the same object until the
        # 2026-08-11 ``zeta_nband`` decoupling: ``nband`` used to set BOTH the
        # χ0/Σ band-sum top ``b4`` and the top of the ζ fit's own band ranges,
        # so the stored band axis and the ζ-fit window could not differ.  With
        # ``zeta_nband < nband`` the producer fits ζ on a strict SUB-window of
        # the band axis it then stores, and a refit that fitted the whole axis
        # would be fitting a DIFFERENT ζ — with every shape still matching,
        # which is how this would go unnoticed.  The slice is the same one
        # ``--refit-window=bse`` takes; the difference is that this window IS
        # the producer's, so the tile null remains the gate.
        _zw = _zeta_fit_window_of(_prov)
        if _zw is not None and (_zw[1] - _zw[0]) != int(zx["nb"]):
            zx = refit_window_view(zx, _zw, log_fn=log_fn,
                                   degeneracy_mode=degeneracy_mode,
                                   degeneracy_tol_ry=degeneracy_tol_ry,
                                   window_mode="zeta")
        if _zw is not None and (int(band_range[0]), int(band_range[1])) != _zw:
            # LENGTH IS NOT IDENTITY.  The check below compares band COUNTS,
            # so a deck whose window has the right width at the wrong origin
            # would sail through it and fit ζ' on the wrong bands with no
            # shape error anywhere.  The producer wrote down which bands;
            # compare against those.
            raise SystemExit(
                f"exciton_bands --refit-window=zeta: the deck's band window "
                f"[{band_range[0]}, {band_range[1]}) (nelec−nval, nelec+ncond) "
                f"is not the window the producer fitted ζ on, which "
                f"{os.path.basename(str(_prov_src))}'s fit_provenance records "
                f"as [{_zw[0]}, {_zw[1]}).  The refit reproduces the "
                f"producer's ζ from the pair densities of the producer's "
                f"window, so it has to BE that window.  Set the deck's "
                f"nval/ncond to reach exactly [{_zw[0]}, {_zw[1]}) — on a "
                f"decoupled bundle (zeta_nband < nband) that is "
                f"nval+ncond = {_zw[1] - _zw[0]}, NOT nband — or run "
                f"--refit-window=bse, which fits ζ' on the deck's window and "
                f"certifies on the contracted object instead.")
    if nb != zx["nb"]:
        raise SystemExit(
            f"exciton_bands --vq-mode=refit: the ζ-FIT window is nb={nb} "
            f"(deck nval+ncond; fH spans {nb_wide} = that plus {n_guard} "
            f"guard band(s)) but the ζ the refit fits against "
            f"carries nb={zx['nb']}.  Under the default "
            f"``--refit-window=zeta`` the refit RE-FITS zeta at the target Q "
            f"from the pair densities of the PRODUCER's window, so it has to "
            f"be that window — a narrower one gives a different zeta and the "
            f"on-grid TILE null would (correctly) refuse it.  Two ways "
            f"forward:\n"
            f"  * set the deck's nval/ncond to the GW run's "
            f"({zx['nb']} bands total); number_val_bands_fine/number_cond_bands_fine still choose the BSE "
            f"window inside it.  The guards also enter the nodal fit, whose "
            f"printed [nodes] metric line says whether that wider state set "
            f"is represented;\n"
            f"  * or ``--refit-window=bse``, which fits ζ' on the DECK's "
            f"window instead (the BSE window plus its guard bands) and "
            f"certifies on the CONTRACTED object — on-grid BSE eigenvalues, "
            f"refit route vs stored route — because a windowed ζ' cannot and "
            f"must not reproduce the stored V_qmunu tiles.")
    fg = tuple(int(x) for x in meta.fft_grid)
    assert fg == (zx["nx"], zx["ny"], zx["nz"]), \
        f"WFN FFT grid {fg} != zeta_q.h5 grid {(zx['nx'], zx['ny'], zx['nz'])}"
    n_rtot = zx["n_rtot"]

    # ── THE TWO-WINDOW CONTRACT, announced ───────────────────────────────
    # Same shape of report and the same thresholds as ``exciton_bands``'s own
    # guard-band block, because it is the same quantity: bands above what the
    # caller reads, kept so the f-shoulder lands on nobody.  Below four is the
    # measured shoulder depth on the probed parents; above sixteen is the
    # documented on-grid cliff, which is not hypothetical (MoS2/640c on-grid
    # |Δε_c| ~1 meV at nband ≤ 48 against ~955 meV at nband 80).
    log_fn(f"  [refit] two-window contract: ζ' is fitted on bands "
           f"[{band_range[0]}, {band_range[1]}) ({nb} bands, the producer's); "
           f"fH spans [{band_range_fh[0]}, {band_range_fh[1]}) ({nb_wide} "
           f"bands) = that plus {n_guard} guard band(s).  Galerkin capacity "
           f"needs n_mu*n_s = {int(zx['n_mu']) * ns} >= nk*nb_fh = "
           f"{nk * nb_wide}"
           + ("" if int(zx["n_mu"]) * ns >= nk * nb_wide else
              "  ** SHORT — build_fH_R's orthonormality gate decides **"))
    if n_guard < 4:
        log.warning(f"only {n_guard} guard band(s) above the ζ-fit "
                    f"window.  f(ε) ≡ 0 for ε ≥ max_k ε[nb_fh−1], and the dead "
                    f"set measured FOUR bands deep on a 20-band window and TWO on "
                    f"a 52-band one (2026-08-11-fifth-wall-is-the-f-transform-"
                    f"shoulder.md §2), so the top of the ζ window may come back "
                    f"from eigh as an arbitrary null-space direction.  The "
                    f"f-shoulder gate in compute_wfns_fi is what decides — it "
                    f"prints the dead set's actual depth on THIS deck; this is "
                    f"the warning that makes it cheap to act on.",
                    extra=message(
                        id="refit_guard_bands_few",
                        found=("guard bands above the zeta-fit window", str(n_guard)),
                        needs="at least 4",
                        fix="raise nband/ncond so the f-transform shoulder is cleared"))
    if n_guard > 16:
        log.warning(f"{n_guard} guard bands is a LARGE interp window and "
                    f"a large window does not improve — past a system-dependent "
                    f"cliff it WRECKS — the recovered on-grid energies (MoS2/640c: "
                    f"~1 meV at nband<=48, ~955 meV at nband 80).  Keep the guards "
                    f"just deep enough to clear the f-shoulder.",
                    extra=message(
                        id="refit_guard_bands_many",
                        found=("guard bands above the zeta-fit window", str(n_guard)),
                        needs="at most 16",
                        fix="lower nband toward the BSE window"))

    # The compact selected-state factor is the persistent α basis.  Its
    # physical rows and the ζ-window ψ rows are regenerated together for one
    # bounded r slab by ``isdf.galerkin.iter_galerkin_rchunks``.  This replaces
    # the old full-grid host Ψ plus dense projector/B materialisation.
    if int(r_chunk) <= 0:
        raise ValueError(f"refit_prepare: r_chunk={r_chunk} must be positive")
    # One low-memory WFN carrier.  This is a storage schedule only; the
    # Galerkin factor was already fitted.  Sixteen is the established refit
    # carrier, rounded only when a wider process product is the minimum legal
    # band shard.
    band_hint = max(1, min(16, nb_wide))
    from runtime.padding import padded_axis
    band_axis = padded_axis(
        band_hint, mesh_xy, name="BSE refit band carrier",
        spec=band_sphere_spec(), axis=1)
    band_carrier = band_axis.carrier
    band_chunk_ranges = tuple(
        (b0, min(b0 + band_carrier, band_range_fh[1]))
        for b0 in range(band_range_fh[0], band_range_fh[1], band_carrier))
    v_on_set = make_v_on_set(zx, policy, log_fn=log_fn)
    psi_source = build_psi_G_store(
        wfn=wfn, mesh_xy=mesh_xy, meta=meta,
        band_chunk_ranges=band_chunk_ranges, band_pad_to=band_carrier,
        # ``initialize_wfns`` deliberately fitted ``basis`` and ``meta`` from
        # the canonical Pauli spinors even when the QP energies came from a
        # bispinor GW arm.  Its continuation must read the same spinor rows;
        # lifting this second source would change both the spin dimension and
        # the fitted nodal gauge underneath the refit.
        bispinor=False)
    from common.gpu_utils import shared_device_room
    _refit_room = (int(room_bytes) if room_bytes is not None
                   else shared_device_room("bse.refit_r_chunk"))
    n_band_eff = max(1, min(int(band_carrier), int(nb)))
    r_chunk_eff = _cap_refit_r_chunk(
        int(r_chunk), int(n_rtot), int(nk), int(nb), n_band_eff, _refit_room)
    if r_chunk_eff < int(r_chunk):
        log_fn(f"  [refit] capping r_chunk {int(r_chunk)} -> {r_chunk_eff} "
               f"(nk={nk}, nb={nb}, n_band={n_band_eff}, room={float(_refit_room) / 1e9:.2f} GB)")
    r_chunk_ranges = tuple(
        (r0, min(r0 + int(r_chunk_eff), n_rtot))
        for r0 in range(0, n_rtot, int(r_chunk_eff)))

    # The nodal rows are a least-squares fit, not an orthonormal projection,
    # so ‖c‖² carries no residual; the full-r residual is measured during the
    # first refit pass (iter_galerkin_rchunks receipt) and stored back here.
    gal = gal_zeta = float("nan")
    log_fn(f"  [refit] nodal Galerkin rows (least squares on the centroid "
           f"coefficients): fH window {nb_wide} bands, ζ-fit window {nb} "
           f"bands; full-r residual measured on the first refit pass")
    # Coordinates and on-grid lookup stay owned by SymMaps.  In particular,
    # unfolded_kpts includes a shifted Monkhorst-Pack offset while the integer
    # star labels do not.
    k_frac = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    return {"zx_fit": zx, "window_mode": window_mode,
            "window_abs": (int(band_range[0]), int(band_range[1])),
            "window_abs_fh": (int(band_range_fh[0]), int(band_range_fh[1])),
            "n_guard": int(n_guard), "nb_wide": int(nb_wide),
            "zeta_solve": _zeta_solve,
            "ctilde": ctilde, "B_at_mu": B_at_mu, "enk_sigma": enk_sigma,
            "kgrid_co": (int(meta.nkx), int(meta.nky), int(meta.nkz)),
            "basis": basis, "psi_source": psi_source, "wfn": wfn,
            "meta": meta, "sym": sym, "k_frac": k_frac,
            "r_chunk_ranges": r_chunk_ranges, "n_rtot": n_rtot,
            "r_chunk": int(r_chunk_eff), "galerkin_rel": gal,
            "galerkin_rel_zeta": gal_zeta,
            "rank": rank,
            "v_on_set": v_on_set}


def refit_ongrid_null(zx, rst, V_stored, kgrid_vq, mesh_xy, log_fn=log.debug,
                      q_list=None, tol=5e-2):
    """THE gate: refit at a COARSE q must give back the STORED tile.

    CERTIFY WHERE CONSUMED.  Every off-grid exchange tile this driver writes
    comes out of :func:`refit_vq`, and the only place its answer can be
    checked against something independent is a q where the producer already
    wrote one down.  So before a single off-grid number is used, the same
    call is made at on-grid q and compared to ``V_qmunu[q]``.

    The floor is NOT machine precision and must not be set there: the refit
    reaches the target q through the htransform Galerkin representation of ψ,
    whose full-r residual ``refit_prepare`` prints, and the tile error is
    bounded below by it.  ``tol`` is therefore a REGRESSION bracket on the
    refit-vs-stored ratio, not an accuracy claim — the number that matters is
    printed next to it, and a lane reading this should compare it against the
    Galerkin residual, not against zero.  (The kernel itself is separately
    exact: rebuilding the stored tiles from the STORED ζ with the same entry point
    lands at 3.3e-14, so anything above that is the ψ representation, not the
    Coulomb.)

    NOT APPLICABLE TO A WINDOWED REFIT, and this refuses rather than being
    re-tuned.  ``--refit-window=bse`` fits ζ' on the BSE window, so ζ' ≠ ζ and
    the stored tiles — a full-ζ-fit-window object — are not the answer this
    call is computing.  A lane that reached for ``tol`` here to make that pass
    would be widening a bracket around a comparison that has no reason to
    hold.  The gate for that mode is the contracted eigenvalue certification
    in ``exciton_bands``; see :func:`refit_window_view`.

    Returns the list of (q_index, relative error).
    """
    if rst.get("window_mode", "zeta") != "zeta":
        raise SystemExit(
            f"refit_ongrid_null: this is a TILE-level identity against the "
            f"producer's stored V_qmunu, and this refit state was prepared "
            f"with window_mode={rst.get('window_mode')!r} — ζ' is fitted on "
            f"bands {rst.get('window_abs')}, not on the ζ-fit window, so it "
            f"is a DIFFERENT ζ and the stored tiles are not what it computes. "
            f"Certify the contracted object instead (on-grid BSE eigenvalues, "
            f"refit route vs stored route); do not widen ``tol`` here.")
    kg = np.asarray(kgrid_vq, dtype=int)
    if q_list is None:
        # Γ plus the three coarse q furthest from it — the head-dominated
        # slot and the zone-boundary ones, which fail differently.
        idx = np.stack(np.meshgrid(*[np.arange(k) for k in kg],
                                   indexing="ij"), axis=-1).reshape(-1, 3)
        q_list = [tuple(int(v) for v in idx[0])]
        far = np.argsort(-np.sum(np.minimum(idx, kg[None, :] - idx) ** 2,
                                 axis=1))
        for j in far[:3]:
            q_list.append(tuple(int(v) for v in idx[j]))
    sh = NamedSharding(mesh_xy, P("x", "y"))
    out = []
    worst = 0.0
    for (ix, iy, iz) in q_list:
        qfr = np.array([ix, iy, iz], dtype=np.float64)
        qfr = np.where(qfr > kg / 2.0, qfr - kg, qfr) / kg
        # NORMS ON DEVICE.  ``V_stored`` is the loader's sharded (mu, nu, ...)
        # tensor and on a multi-process run it is not fully addressable, so a
        # host gather here would die on exactly the geometry this driver runs
        # at.  jnp reductions over the (x, y) face give the same number and
        # need no gather.
        if hasattr(V_stored, "unfold"):
            q_flat = ((ix % int(kg[0])) * int(kg[1]) + (iy % int(kg[1]))) * int(kg[2]) + (iz % int(kg[2]))
            V_ref = _unstack_xy_row_fn(mesh_xy)(
                V_stored.unfold(mesh_xy, rows=np.asarray([q_flat], dtype=np.int32)),
                device_put_process_local(np.int32(0), NamedSharding(mesh_xy, P())))
        else:
            V_ref = device_put_process_local(
                V_stored[:, :, ix % kg[0], iy % kg[1], iz % kg[2]], sh)
        V_new = refit_vq(zx, rst, qfr, mesh_xy, log_fn=lambda *_: None,
                        n_mu_out=int(V_ref.shape[0]))
        rel = float(jnp.linalg.norm(V_new - V_ref)
                    / jnp.maximum(jnp.linalg.norm(V_ref), 1e-300))
        out.append(((ix, iy, iz), rel))
        worst = max(worst, rel)
        log_fn(f"  [refit-null] q=({ix},{iy},{iz}) frac="
               f"{np.array2string(qfr, precision=4)}: refit vs stored "
               f"V_qmunu rel = {rel:.3e}")
    log_fn(f"  [refit-null] Galerkin full-r residual "
           f"{rst['galerkin_rel']:.3e} (fH) / {rst['galerkin_rel_zeta']:.3e} "
           f"(zeta window)")
    log_fn(f"  [refit-null] worst {worst:.3e} over {len(out)} coarse q "
           f"(bracket {tol:.1e}; the Galerkin full-r residual printed above "
           f"is the physical floor, and the kernel's own on-grid null is "
           f"3.3e-14 — so this number is the htransform representation)")
    if not np.isfinite(worst) or worst > tol:
        raise SystemExit(
            f"exciton_bands: the per-Q exchange REFIT does not reproduce the "
            f"stored V_qmunu at on-grid q (worst relative {worst:.3e} against "
            f"the {tol:.1e} bracket).  Every off-grid tile this run would "
            f"write comes from the same call, so nothing downstream of here "
            f"is worth plotting.  Check the Coulomb-policy stamp "
            f"(sys_dim / mc_average_vcoul_body / bare_coulomb_cutoff) against "
            f"the run that wrote the bundle, and the Galerkin residual "
            f"refit_prepare printed — a large residual there is an htransform "
            f"window problem, not a kernel one.")
    return out


def _bucket_refit_ng(n_g: int, *, align: int = 256) -> int:
    """Round ``n_g`` up to a coarse bucket so varying-``nG`` Q points share compiled executables."""
    n = max(1, int(n_g))
    if n <= 64:
        return 1 << (n - 1).bit_length()
    return ((n + align - 1) // align) * align


@lru_cache(maxsize=32)
def _refit_sphere_plan_cached(
    fft_grid: tuple[int, int, int],
    nmax: tuple[int, int, int],
):
    """Universal ``q``-independent ``SphereBoxPlan`` covering every fit sphere at ``zeta_cutoff``."""
    from common.sphere_fft import SphereBoxPlan

    if all(2 * n + 1 >= g for n, g in zip(nmax, fft_grid)):
        return SphereBoxPlan.full(fft_grid)
    supports = tuple(np.arange(-n, n + 1, dtype=np.int32) for n in nmax)
    return SphereBoxPlan(fft_grid, supports)


def _refit_sphere_plan(zx):
    """Return the universal ``q``-independent ``SphereBoxPlan`` for ``zx``."""
    Kmax = float(np.sqrt(zx["zeta_cutoff"]))
    nmax = tuple(
        int(np.ceil(Kmax / np.linalg.norm(zx["bvec"][i]))) + 1
        for i in range(3)
    )
    fft_grid = (int(zx["nx"]), int(zx["ny"]), int(zx["nz"]))
    return _refit_sphere_plan_cached(fft_grid, nmax)


def _pad_refit_sphere_idx(sphere_idx_1d: np.ndarray, ng_pad: int, plan_3d) -> tuple[np.ndarray, np.ndarray]:
    """Pad 1-D full-box ``sphere_idx`` to ``ng_pad`` and map to compact ``plan_3d`` indices + valid mask."""
    raw = np.asarray(sphere_idx_1d, dtype=np.int32).reshape(-1)
    ng = int(raw.size)
    if ng > ng_pad:
        raise ValueError(f"_pad_refit_sphere_idx: ng={ng} exceeds ng_pad={ng_pad}")
    padded = np.full((ng_pad,), -1, dtype=np.int32)
    padded[:ng] = raw
    n_rtot = int(plan_3d.full_size)
    valid = (padded >= 0) & (padded < n_rtot)
    compact = plan_3d.compact_box_index_np(padded)
    out_vol = int(plan_3d.bbox_size if not plan_3d.is_full else n_rtot)
    valid = valid & (compact >= 0) & (compact < out_vol)
    c_sph = np.where(valid, compact, 0).astype(np.int32)
    return c_sph, valid


def _pad_refit_v(v_j, ng_pad: int) -> np.ndarray:
    """Zero-pad Coulomb weights ``v_j`` to ``ng_pad`` so padded G-columns contribute exact ``0.0``."""
    arr = np.asarray(v_j).reshape(-1)
    ng = int(arr.size)
    if ng == ng_pad:
        return arr
    if ng > ng_pad:
        raise ValueError(f"_pad_refit_v: ng={ng} exceeds ng_pad={ng_pad}")
    out = np.zeros((ng_pad,), dtype=arr.dtype)
    out[:ng] = arr
    return out


@lru_cache(maxsize=32)
def _refit_gflat_accum_kernel(
    mesh_xy: Mesh,
    fft_grid: tuple[int, int, int],
    n_mu_padded: int,
    r_len: int,
    ng_pad: int,
    plan_3d,
    tile_bytes: int,
):
    """Cached, shape-bucketed r-chunk -> G-flat accumulator with traced ``q`` & ``sphere_idx``.

    Keeps ``qvec_frac``, compact sphere indices, and padded valid mask as traced
    operands so every Q-point in the same ``ng_pad`` bucket shares one compiled
    executable with zero per-Q / per-``nG`` XLA recompiles.
    """
    from jax import shard_map
    from runtime.tiles import tile_units

    nx, ny, nz = fft_grid
    n_rtot = nx * ny * nz
    out_vol = int(plan_3d.bbox_size if not plan_3d.is_full else n_rtot)
    p_prod = int(mesh_xy.shape["x"]) * int(mesh_xy.shape["y"])
    n_mu_local = int(n_mu_padded) // p_prod
    cs = max(1, min(int(tile_units(n_rtot * 16, n_mu_local, cap_bytes=tile_bytes)), n_mu_local))
    n_chunks = (n_mu_local + cs - 1) // cs
    pad_n = n_chunks * cs - n_mu_local
    gflat_spec = P(None, ("x", "y"), None)

    @partial(
        shard_map,
        mesh=mesh_xy,
        in_specs=(gflat_spec, gflat_spec, P(), P(), P(), P()),
        out_specs=gflat_spec,
        check_vma=False,
    )
    def _kernel(rchunk, gflat_acc, r0, c_sph, valid, qw):
        rch = rchunk[0]      # (n_mu_local, r_len)
        acc = gflat_acc[0]   # (n_mu_local, ng_pad)
        j_idx = jnp.arange(r_len, dtype=jnp.int32)
        raw_idx = r0 + j_idx
        valid_r = raw_idx < jnp.int32(n_rtot)
        r_idx = jnp.minimum(raw_idx, jnp.int32(n_rtot - 1))
        ny_nz = jnp.int32(ny * nz)
        rx = r_idx // ny_nz
        ry = (r_idx // jnp.int32(nz)) % jnp.int32(ny)
        rz = r_idx % jnp.int32(nz)
        phx = jnp.exp(-2j * jnp.pi * qw[0] * (jnp.arange(nx, dtype=jnp.float64) / nx))
        phy = jnp.exp(-2j * jnp.pi * qw[1] * (jnp.arange(ny, dtype=jnp.float64) / ny))
        phz = jnp.exp(-2j * jnp.pi * qw[2] * (jnp.arange(nz, dtype=jnp.float64) / nz))
        phase = jnp.where(valid_r, phx[rx] * phy[ry] * phz[rz], 0.0)[None, :]
        # Shift-align tail chunks (r0 + r_len > n_rtot) without XLA clamping drift.
        shift = jnp.maximum(jnp.int32(0), r0 + jnp.int32(r_len) - jnp.int32(n_rtot))
        eff_r0 = r0 - shift
        src_idx = j_idx - shift
        in_bounds = (src_idx >= 0) & (r0 + src_idx < jnp.int32(n_rtot))
        safe_src = jnp.clip(src_idx, 0, max(r_len - 1, 0))

        def _eval_chunk(sub_rch):
            sub = sub_rch * phase
            sub_aligned = jnp.where(
                in_bounds[None, :],
                jnp.take(sub, safe_src, axis=-1),
                0,
            )
            buf = jnp.zeros((sub.shape[0], n_rtot), dtype=sub.dtype)
            buf = lax.dynamic_update_slice_in_dim(buf, sub_aligned, eff_r0, axis=-1)
            G = plan_3d.rbox_to_compact(
                buf.reshape(sub.shape[0], nx, ny, nz),
                norm="backward",
                mesh=mesh_xy,
            ).reshape(sub.shape[0], out_vol)
            contrib = jnp.take(G, c_sph, axis=-1, mode="clip")
            return jnp.where(valid[None, :], contrib, 0)

        if n_chunks == 1:
            return (acc + _eval_chunk(rch))[None, :, :]

        if pad_n:
            rch = jnp.pad(rch, ((0, pad_n), (0, 0)))
            acc = jnp.pad(acc, ((0, pad_n), (0, 0)))

        def _body(carry, i):
            i0 = i * cs
            sub_rch = lax.dynamic_slice_in_dim(rch, i0, cs, axis=0)
            sub_acc = lax.dynamic_slice_in_dim(carry, i0, cs, axis=0)
            return lax.dynamic_update_slice_in_dim(
                carry, sub_acc + _eval_chunk(sub_rch), i0, axis=0), None

        acc, _ = lax.scan(_body, acc, jnp.arange(n_chunks, dtype=jnp.int32), unroll=1)
        if pad_n:
            acc = acc[:n_mu_local]
        return acc[None, :, :]

    return jax.jit(_kernel, donate_argnums=(1,))


def _sphere_millers(zx, qw):
    """All Miller G with |bᵀ(qw+G)|² ≤ zeta_cutoff (the fit sphere at qw)."""
    Kmax = np.sqrt(zx["zeta_cutoff"])
    nmax = [int(np.ceil(Kmax / np.linalg.norm(zx["bvec"][i]))) + 1
            for i in range(3)]
    gr = [np.arange(-n, n + 1) for n in nmax]
    GX, GY, GZ = np.meshgrid(*gr, indexing="ij")
    Gall = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], 0)
    K2 = np.sum((zx["bvec"].T @ (np.asarray(qw)[:, None]
                                 + Gall.astype(np.float64))) ** 2, axis=0)
    return np.ascontiguousarray(Gall[:, K2 <= zx["zeta_cutoff"]])


_REFIT_KERNELS: dict = {}
_REFIT_CHUNK_KERNELS: dict = {}
_REFIT_MU_PAD_KERNELS: dict = {}


def _refit_kernels(nk, nb, ns, n_mu, mesh_xy: Mesh, *, room_bytes: int | None = None):
    """The refit's face programs, cached on the shapes, the mesh and the GEMM room: X (the
    pair density at the centroids, its pair axis zero-padded to tile the mesh) at
    ``P(None,'x','y')``; the Hermitised C = XᴴX; and ζ = B(BᴴZ) for the producer's
    charge factor B (:func:`isdf.core._factor_c_q_face`).  ``_x`` contracts strictly
    inside ``shard_map`` onto ``P(None,'x','y')`` without materializing a replicated
    ``(nk, nb, nb, n_mu)`` intermediate.
    """
    from common.gpu_utils import shared_device_room
    from distrib_la import matmul
    from lxkit import memory as _lx_memory
    raw_room = (int(room_bytes) if room_bytes is not None
                else int(shared_device_room("BSE refit GEMM")))
    room = _lx_memory.bucket(max(0, raw_room))
    key = (nk, nb, ns, n_mu, mesh_xy, room)
    hit = _REFIT_KERNELS.get(key)
    if hit is not None:
        return hit
    from runtime.padding import padded_mu_extent
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ndev, n = int(mesh_xy.devices.size), int(padded_mu_extent(n_mu, mesh_xy))
    m = nk * nb * nb
    m_pad = -(-m // ndev) * ndev            # zero pair rows and pad centroids: C's logical block unchanged
    m_loc = m_pad // px
    n_loc = n // py
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    psi_y_sh = NamedSharding(mesh_xy, P(None, None, None, "y"))
    mm = partial(matmul, mesh=mesh_xy, batched_route="auto", budget_bytes=room)

    @partial(
        jax.shard_map,
        mesh=mesh_xy,
        in_specs=(P(None, None, None, "y"), P(None, None, None, "y")),
        out_specs=P(None, "x", "y"),
        check_vma=False,
    )
    def _x_local(pm_loc, pn_loc):
        ix = lax.axis_index("x")
        iy = lax.axis_index("y")
        row_idx = ix * jnp.int32(m_loc) + jnp.arange(m_loc, dtype=jnp.int32)
        row_valid = row_idx < jnp.int32(m)
        safe_row = jnp.where(row_valid, row_idx, jnp.int32(0))
        k_i = safe_row // jnp.int32(nb * nb)
        rem = safe_row % jnp.int32(nb * nb)
        m_i = rem // jnp.int32(nb)
        n_i = rem % jnp.int32(nb)
        pm_s = pm_loc[k_i, m_i]
        pn_s = pn_loc[k_i, n_i]
        tile = jnp.sum(jnp.conj(pm_s) * pn_s, axis=1)
        col_idx = iy * jnp.int32(n_loc) + jnp.arange(n_loc, dtype=jnp.int32)
        col_valid = col_idx < jnp.int32(n_mu)
        tile = jnp.where(row_valid[:, None] & col_valid[None, :], tile, 0)
        return tile[None, :, :]

    @partial(jax.jit, out_shardings=face)
    def _x(psi_m_mu, psi_mu):
        # X[k,m,n,μ] = Σ_s conj(u^{ht}_{m,k−q,s}(μ)) u_{n,k,s}(μ)  (spin-traced)
        # htransform targets are physical centroids; the restart loader
        # carries them padded over all ranks. Pad inside the face program.
        if psi_m_mu.shape[-1] > n_mu:
            raise ValueError("htransform centroid extent exceeds the restart carrier")
        if psi_m_mu.shape[-1] < n:
            psi_m_mu = jnp.pad(psi_m_mu, ((0, 0), (0, 0), (0, 0),
                                          (0, n - psi_m_mu.shape[-1])))
        if psi_mu.shape[-1] < n:
            psi_mu = jnp.pad(psi_mu, ((0, 0), (0, 0), (0, 0),
                                      (0, n - psi_mu.shape[-1])))
        pm_y = jax.lax.with_sharding_constraint(psi_m_mu, psi_y_sh)
        pn_y = jax.lax.with_sharding_constraint(psi_mu, psi_y_sh)
        return _x_local(pm_y, pn_y)

    @partial(jax.jit, out_shardings=face)
    def _gram(Xf):
        C = mm(Xf, Xf, transa="C")
        return 0.5 * (C + jnp.conj(transpose_xy(C, mesh_xy)))

    @partial(jax.jit, out_shardings=face)
    def _apply(B, Z):                       # ζ (1, n, r) on the face, r padded to tile; pad rows zero
        r = int(Z.shape[-1])
        Zf = jnp.pad(Z, ((0, n - n_mu), (0, -(-r // ndev) * ndev - r)))[None]
        return mm(B, mm(B, jax.lax.with_sharding_constraint(Zf, face), transa="C"))

    kernels = (_x, _gram, _apply)
    _REFIT_KERNELS[key] = kernels
    return kernels


def _refit_chunk_kernels(nk, nb, ns, n_mu, rank, n_band, r_carrier):
    """One compile family for a bounded Galerkin/pair-density slab."""
    key = (nk, nb, ns, n_mu, rank, n_band, r_carrier)
    hit = _REFIT_CHUNK_KERNELS.get(key)
    if hit is not None:
        return hit

    @jax.jit
    def _psi_m(c_m, basis_chunk):
        return jnp.einsum(
            "kam,asr->kmsr", c_m,
            basis_chunk.reshape(rank, ns, r_carrier), optimize=True)

    @jax.jit
    def _z_part(psi_m, psi_n, X_part):
        rho = jnp.einsum(
            "kmsr,knsr->kmnr", jnp.conj(psi_m),
            psi_n.reshape(nk, n_band, ns, r_carrier), optimize=True)
        return (jnp.conj(X_part).reshape(nk * nb * n_band, n_mu).T
                @ rho.reshape(nk * nb * n_band, r_carrier))

    out = (_psi_m, _z_part)
    _REFIT_CHUNK_KERNELS[key] = out
    return out


_REFIT_BATCHED_Z_KERNELS: dict = {}


def _refit_batched_z_kernel(nk: int, nb: int, ns: int, n_mu: int, rank: int,
                            n_band: int, r_carrier: int, stored: bool):
    """Fused + Q-batched ``_psi_m + _z_part`` kernel (1 dispatch across all ``b_q``).

    Maps over the ``b_q`` axis inside ONE JIT via ``lax.map`` so ``basis_chunk``
    and ``psi_n`` stay loop-invariant, ``pm`` is fused directly into ``rho``
    without returning to Python, and peak memory remains bounded to 1 Q-point.
    """
    key = (int(nk), int(nb), int(ns), int(n_mu), int(rank),
           int(n_band), int(r_carrier), bool(stored))
    hit = _REFIT_BATCHED_Z_KERNELS.get(key)
    if hit is not None:
        return hit

    if stored:
        @jax.jit
        def _batched_stored(kqs_stack, psi_zeta_stored, psi_n, X4_stack):
            pn = psi_n.reshape(nk, n_band, ns, r_carrier)

            def _one(xs):
                kqs_j, X_part = xs
                pm = psi_zeta_stored[kqs_j]
                rho = jnp.einsum("kmsr,knsr->kmnr", jnp.conj(pm), pn, optimize=True)
                return (jnp.conj(X_part).reshape(nk * nb * n_band, n_mu).T
                        @ rho.reshape(nk * nb * n_band, r_carrier))

            return lax.map(_one, (kqs_stack, X4_stack))

        _REFIT_BATCHED_Z_KERNELS[key] = _batched_stored
        return _batched_stored

    @jax.jit
    def _batched_ht(c_m_stack, basis_chunk, psi_n, X4_stack):
        basis_3d = basis_chunk.reshape(rank, ns, r_carrier)
        pn = psi_n.reshape(nk, n_band, ns, r_carrier)

        def _one(xs):
            c_m_j, X_part = xs
            pm = jnp.einsum("kam,asr->kmsr", c_m_j, basis_3d, optimize=True)
            rho = jnp.einsum("kmsr,knsr->kmnr", jnp.conj(pm), pn, optimize=True)
            return (jnp.conj(X_part).reshape(nk * nb * n_band, n_mu).T
                    @ rho.reshape(nk * nb * n_band, r_carrier))

        return lax.map(_one, (c_m_stack, X4_stack))

    _REFIT_BATCHED_Z_KERNELS[key] = _batched_ht
    return _batched_ht


def _pad_refit_zeta_for_gflat(
    zeta,
    *,
    n_mu_padded: int,
    mesh_xy: Mesh,
    r_len_target: int | None = None,
    r_valid=None,
    n_mu_logical: int | None = None,
):
    """Zero-pad and place one logical ζ slab in the producer's μ layout at constant ``r_len_target``.

    Accepts either a 2D ``(n_mu, r_len)`` array or a 3D ``(1, n_face, r_pad)``
    face output directly from ``apply_zeta`` (fusing the slice, zero-pad to
    ``r_len_target``, and traced ``r_valid`` mask into one cached JIT so tail
    r-chunks trigger zero extra XLA compiles).
    """
    is_3d = (zeta.ndim == 3)
    if is_3d:
        n_mu_src = int(zeta.shape[1])
        r_src = int(zeta.shape[2])
        n_mu_keep = int(n_mu_logical) if n_mu_logical is not None else min(n_mu_src, int(n_mu_padded))
    else:
        n_mu_src, r_src = (int(v) for v in zeta.shape)
        n_mu_keep = int(n_mu_logical) if n_mu_logical is not None else n_mu_src
    r_tgt = int(r_len_target) if r_len_target is not None else r_src
    has_mask = r_valid is not None
    key = (mesh_xy, is_3d, n_mu_src, n_mu_keep, int(n_mu_padded), r_src, r_tgt, has_mask)
    fn = _REFIT_MU_PAD_KERNELS.get(key)
    if fn is None:
        out = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))

        if has_mask:
            @partial(jax.jit, out_shardings=out)
            def _pad_masked(z, rv):
                z2 = z[0, :n_mu_keep, :min(r_src, r_tgt)] if is_3d else z[:n_mu_keep, :min(r_src, r_tgt)]
                r_pad_add = max(0, r_tgt - int(z2.shape[1]))
                z3 = jnp.pad(z2[None], ((0, 0),
                                        (0, int(n_mu_padded) - n_mu_keep),
                                        (0, r_pad_add)))
                mask = jnp.arange(r_tgt, dtype=jnp.int32) < rv
                return jnp.where(mask[None, None, :], z3, 0)
            fn = _REFIT_MU_PAD_KERNELS[key] = _pad_masked
        else:
            @partial(jax.jit, out_shardings=out)
            def _pad(z):
                z2 = z[0, :n_mu_keep, :min(r_src, r_tgt)] if is_3d else z[:n_mu_keep, :min(r_src, r_tgt)]
                r_pad_add = max(0, r_tgt - int(z2.shape[1]))
                return jnp.pad(z2[None], ((0, 0),
                                          (0, int(n_mu_padded) - n_mu_keep),
                                          (0, r_pad_add)))
            fn = _REFIT_MU_PAD_KERNELS[key] = _pad
    return fn(zeta, r_valid) if has_mask else fn(zeta)


@lru_cache(maxsize=8)
def _refit_take_k_fn():
    @jax.jit
    def _take(arr, idx):
        return jnp.take(arr, idx, axis=0)
    return _take


@lru_cache(maxsize=8)
def _refit_row_index_fn():
    @jax.jit
    def _row(arr, j):
        return lax.dynamic_index_in_dim(arr, j, axis=0, keepdims=False)
    return _row


@lru_cache(maxsize=16)
def _refit_xf_to_x4_fn(nk: int, nb: int, n_mu: int):
    @jax.jit
    def _to_x4(Xf):
        return Xf[0, :nk * nb * nb, :n_mu].reshape(nk, nb, nb, n_mu)
    return _to_x4


@lru_cache(maxsize=16)
def _refit_zeros_gflat_fn(mesh_xy: Mesh, n_mu_padded: int, ng_pad: int):
    gflat_sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))

    @partial(jax.jit, out_shardings=gflat_sh)
    def _zeros():
        return jnp.zeros((1, n_mu_padded, ng_pad), jnp.complex128)

    return _zeros


@lru_cache(maxsize=8)
def _refit_stack_axis0_fn():
    @jax.jit
    def _stack(items):
        return jnp.stack(items, axis=0)
    return _stack


@lru_cache(maxsize=8)
def _refit_concat_axis1_fn():
    @jax.jit
    def _concat(parts):
        return jnp.concatenate(parts, axis=1)
    return _concat


@lru_cache(maxsize=16)
def _refit_slice_x4_band_fn(n_band: int):
    @jax.jit
    def _sl(X4_stack, n0):
        return lax.dynamic_slice_in_dim(X4_stack, n0, n_band, axis=3)
    return _sl


@lru_cache(maxsize=8)
def _refit_add_donate_fn():
    @partial(jax.jit, donate_argnums=(0,))
    def _add(acc, contrib):
        return acc + contrib
    return _add


@lru_cache(maxsize=16)
def _refit_pad_z_r_fn(r_cur: int, r_target: int):
    pad_r = int(r_target) - int(r_cur)

    @jax.jit
    def _pad(z_stack):
        return jnp.pad(z_stack, ((0, 0), (0, 0), (0, pad_r)))

    return _pad


@lru_cache(maxsize=16)
def _refit_pad_last_axis_fn(mesh_xy: Mesh, spec: P, ndim: int, r_cur: int, r_target: int):
    pad_r = int(r_target) - int(r_cur)
    pad_width = ((0, 0),) * (int(ndim) - 1) + ((0, pad_r),)
    out_sh = NamedSharding(mesh_xy, spec)

    @partial(jax.jit, out_shardings=out_sh)
    def _pad(arr):
        return jnp.pad(arr, pad_width)

    return _pad


def close_refit_state(rst: dict) -> None:
    """Collectively-safe explicit release of a streamed refit's resources."""
    source = rst.pop("psi_source", None)
    if source is not None:
        source.close()
    wfn = rst.pop("wfn", None)
    if wfn is not None:
        wfn.close()


def _dedup_frac_mod1(q_arr: np.ndarray, tol: float = 1e-11):
    """Deduplicate fractional vectors modulo Z^3; returns ``(q_uniq, inv_idx)``."""
    arr = np.asarray(q_arr, dtype=np.float64).reshape(-1, 3)
    if arr.shape[0] == 0:
        return arr, np.empty((0,), dtype=np.int32)
    q_mod = np.mod(arr, 1.0)
    q_mod = np.where(np.abs(q_mod - 1.0) <= tol, 0.0, q_mod)
    q_mod = np.where(np.abs(q_mod) <= tol, 0.0, q_mod)
    keys = np.rint(q_mod / tol).astype(np.int64)
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    rank_of = np.empty_like(order)
    rank_of[order] = np.arange(order.size)
    return arr[first_idx[order]], rank_of[inv].astype(np.int32)


def _refit_q_batch_size(n_u: int, nk: int, nb: int, n_mu: int, rank: int,
                        max_ng: int, mesh_xy: Mesh, *,
                        room_bytes: int | None = None) -> int:
    """Byte-driven Q-batch size for loop-inverted ``refit_vq_batch``."""
    if n_u <= 1:
        return max(1, int(n_u))
    from common.gpu_utils import shared_device_room
    from runtime.tiles import tile_units
    ndev = max(int(mesh_xy.size), 1)
    bytes_per_q_dev = max(
        1,
        (int(nk) * int(nb) * int(nb) * int(n_mu) * 16
         + int(n_mu) * int(n_mu) * 16
         + int(n_mu) * int(max_ng) * 16) // ndev
        + int(nk) * int(nb) * int(rank) * 16)
    room = int(room_bytes) if room_bytes is not None else shared_device_room("vq_interp.refit_vq_batch")
    if isinstance(room, (int, np.integer)) and int(room) > 0:
        from lxkit import memory
        cap = memory.room_cap_bytes(0.25, floor=1, ceil=1 << 60, room_bytes=int(room))
        return max(1, min(int(n_u), cap // bytes_per_q_dev))
    return max(1, min(int(n_u), int(tile_units(bytes_per_q_dev, int(n_u)))))


def _dedup_refit_q_stars(qw_uniq: np.ndarray, zx, rst):
    """Deduplicate refit tile momenta by crystal star ``S q_rep == q (mod 1)``.

    Returns ``(qw_star, star_plan)`` where ``star_plan`` is ``None`` when no
    star collapse applies, else a dict carrying ``(irr_idx, sym_idx, sym_perm,
    L_table, n_sym_spatial)`` for exact device-side ``unfold_isdf_operator``.
    """
    n_u = int(qw_uniq.shape[0])
    if n_u <= 1:
        return qw_uniq, None
    sym = rst.get("sym")
    if sym is None:
        return qw_uniq, None
    sym_mats = getattr(sym, "sym_matrices", None)
    translations = getattr(sym, "translations", None)
    sym_mats_k = getattr(sym, "sym_mats_k", None)
    active_rows = getattr(sym, "active_symmetry_rows", None)
    if (sym_mats is None or translations is None
            or sym_mats_k is None or active_rows is None):
        return qw_uniq, None
    sym_mats = np.asarray(sym_mats, dtype=np.int64)
    translations = np.asarray(translations, dtype=np.float64)
    S_all = np.asarray(sym_mats_k, dtype=np.int64)
    n_sp = int(sym_mats.shape[0])
    if n_sp < 1 or S_all.shape[0] < 2 * n_sp:
        return qw_uniq, None

    n_mu_log = int(zx.get("n_mu_logical", zx["n_mu"]))
    sym_perm = L_table = None
    tables = zx.get("qirr_tables")
    if (tables is not None and int(tables.n_sym_spatial) == n_sp
            and int(tables.sym_perm.shape[1]) == n_mu_log
            and int(tables.sym_perm.shape[0]) == 2 * n_sp):
        sym_perm = np.asarray(tables.sym_perm, dtype=np.int32)
        L_table = np.asarray(tables.L_table, dtype=np.int64)
    else:
        rmu_frac = zx.get("rmu_frac")
        if rmu_frac is None:
            return qw_uniq, None
        rmu_log = np.asarray(rmu_frac[:n_mu_log], dtype=np.float64)
        cand_lats = []
        basis = rst.get("basis")
        if basis is not None and getattr(basis, "node_lattice", None) is not None:
            cand_lats.append(tuple(int(v) for v in basis.node_lattice))
        meta = rst.get("meta")
        if meta is not None and getattr(meta, "fft_grid", None) is not None:
            cand_lats.append(tuple(int(v) for v in meta.fft_grid))
        if all(k in zx for k in ("nx", "ny", "nz")):
            cand_lats.append((int(zx["nx"]), int(zx["ny"]), int(zx["nz"])))
        chosen_lat = None
        for lat in cand_lats:
            scaled = rmu_log * np.asarray(lat, dtype=np.float64)[None, :]
            if np.allclose(scaled, np.rint(scaled), atol=1e-9):
                chosen_lat = lat
                break
        if chosen_lat is None:
            return qw_uniq, None
        import symmetry_maps
        rows_int = np.rint(
            rmu_log * np.asarray(chosen_lat, dtype=np.float64)[None, :]
        ).astype(np.int64) % np.asarray(chosen_lat, dtype=np.int64)[None, :]
        sym_perm, L_table = symmetry_maps.centroid_source_map_and_wrap(
            rows_int, sym_mats, translations, chosen_lat,
            validate=False, extend_trs=True)
        sym_perm = np.asarray(sym_perm, dtype=np.int32)
        L_table = np.asarray(L_table, dtype=np.int64)

    # Filter active symmetry rows to operations preserving k_frac, slab z-axis
    # (when 2D), and centroid orbit bijection.
    k_frac = np.asarray(rst["k_frac"], dtype=np.float64)
    k_mod = np.mod(k_frac, 1.0)
    k_mod = np.where(np.abs(k_mod - 1.0) <= 1e-9, 0.0, k_mod)
    k_set = {tuple(int(v) for v in np.rint(k * 1e6).astype(np.int64)) for k in k_mod}
    is_slab = (str((zx.get("policy") or {}).get("sys_dim", "")).strip() == "2")
    ident_range = np.arange(n_mu_log, dtype=np.int32)
    usable_rows = []
    for s_raw in np.asarray(active_rows, dtype=np.int64).ravel():
        s = int(s_raw)
        if s < 0 or s >= sym_perm.shape[0]:
            continue
        if not np.array_equal(np.sort(sym_perm[s]), ident_range):
            continue
        S = S_all[s]
        if is_slab and (abs(int(S[2, 2])) != 1 or np.any(S[2, :2] != 0) or np.any(S[:2, 2] != 0)):
            continue
        rot_k = np.mod((S @ k_frac.T).T, 1.0)
        rot_k = np.where(np.abs(rot_k - 1.0) <= 1e-9, 0.0, rot_k)
        if all(tuple(int(v) for v in np.rint(k * 1e6).astype(np.int64)) in k_set
               for k in rot_k):
            usable_rows.append(s)
    if len(usable_rows) <= 1:
        return qw_uniq, None

    rep_list = []
    star_irr = np.empty(n_u, dtype=np.int32)
    star_sym = np.empty(n_u, dtype=np.int32)
    for i in range(n_u):
        qi = qw_uniq[i]
        found = False
        for r_idx, qr in enumerate(rep_list):
            for s in usable_rows:
                diff = S_all[s] @ qr - qi
                if np.max(np.abs(diff - np.rint(diff))) <= 1e-10:
                    star_irr[i] = r_idx
                    star_sym[i] = s
                    found = True
                    break
            if found:
                break
        if not found:
            star_irr[i] = len(rep_list)
            star_sym[i] = 0
            rep_list.append(qi)

    n_star = len(rep_list)
    if n_star >= n_u:
        return qw_uniq, None
    return np.stack(rep_list, axis=0), {
        "irr_idx": star_irr,
        "sym_idx": star_sym,
        "sym_perm": sym_perm,
        "L_table": L_table,
        "n_sym_spatial": n_sp,
        "n_mu_logical": n_mu_log,
    }


def refit_vq_batch(zx, rst, q_tile_list, mesh_xy: Mesh, log_fn=log.debug,
                   m_leg: str = "htransform", *, n_mu_out=None,
                   room_bytes: int | None = None):
    """Loop-inverted batched ζ refit for a sequence of tile momenta ``q_tile_list``.

    Eliminates redundant ``build_fH_R`` and ``iter_galerkin_rchunks`` WFN FFTs
    across a Q-path:
      1. Deduplicates identical wrapped tile momenta ``q_tile``, collapses
         crystal-star equivalents ``S q_rep == q (mod 1)``, and deduplicates
         all ``(k - q) mod 1`` htransform points across each byte-bounded Q-batch.
      2. Runs ONE ``compute_wfns_fi`` call per Q-batch.
      3. Inverts the loop order so ``iter_galerkin_rchunks`` streams and FFTs
         the coarse WFN ONCE per Q-batch instead of once per Q (10-40x fewer
         WFN FFTs on a typical path).
      4. Expands star-partner ``V(Q)`` tiles on device via exact
         ``symmetry_maps.unfold_isdf_operator(..., trs_rule='conj')``.

    Returns a list of ``len(q_tile_list)`` complex128 device faces ``(n_μ, n_μ)``
    on ``P('x', 'y')`` matching single-Q :func:`refit_vq` verbatim.
    """
    import time as _time

    q_raw = [np.asarray(q, dtype=np.float64).reshape(3) for q in q_tile_list]
    if not q_raw:
        return []
    t0 = _time.time()
    nk, nb, ns, n_mu = int(zx["nk"]), int(zx["nb"]), int(zx["ns"]), int(zx["n_mu"])
    psi_dev = _coarse_device_psi(zx, mesh_xy)
    rank = int(rst["rank"])
    if "zeta_solve" not in rst:
        raise SystemExit(
            "refit_vq: this refit state carries no ``zeta_solve`` — the "
            "(charge_zeta_solve, zeta_rcond) the bundle's ζ was "
            "actually fitted with.  ζ' must be solved the way ζ was or it "
            "differs from ζ in the near-null subspace the producer truncated, "
            "and V_Q is quadratic in that difference.  Build the state with "
            "vq_interp.refit_prepare, which reads the pair from the ζ "
            "file's isdf_header/fit_provenance.")
    kind, rcond = rst["zeta_solve"]
    if kind != "rank_truncate":
        raise ValueError(f"refit_vq: charge_zeta_solve={kind!r}; expected 'rank_truncate'")
    if m_leg not in ("htransform", "stored"):
        raise ValueError(
            f"refit_vq: m_leg={m_leg!r}; expected 'htransform' or 'stored'")

    qw_all = np.stack([q - np.round(q) for q in q_raw], axis=0)
    qw_uniq, q_inv = _dedup_frac_mod1(qw_all)
    n_u = int(qw_uniq.shape[0])
    qw_star, star_plan = _dedup_refit_q_stars(qw_uniq, zx, rst)
    n_star = int(qw_star.shape[0])

    from common.gpu_utils import device_budget_bytes as _refit_dev_budget
    from lxkit import memory as _refit_mem
    _refit_dev_budget()
    _refit_room_bytes = (
        max(0, int(room_bytes)) if room_bytes is not None else int(_refit_mem.room(bucketed=True))
    )
    x_face, gram, apply_zeta = _refit_kernels(
        nk, nb, ns, n_mu, mesh_xy, room_bytes=_refit_room_bytes)
    from gw.v_q_g_flat import coulomb_gram_gflat
    from isdf.core import _factor_c_q_face
    from isdf.galerkin import iter_galerkin_rchunks
    from runtime import tiles as _rt_tiles
    from runtime.padding import padded_mu_extent

    ndev = max(int(mesh_xy.devices.size), 1)
    n_mu_padded = padded_mu_extent(n_mu, mesh_xy)
    n_mu_logical = int(zx.get("n_mu_logical", n_mu))
    zeta_b0 = int(rst["window_abs"][0])
    rep = NamedSharding(mesh_xy, P())
    v_kernel = rst.get("v_on_set", None)
    fft_grid_t = (int(zx["nx"]), int(zx["ny"]), int(zx["nz"]))
    plan_3d = _refit_sphere_plan(zx)
    tile_bytes = int(_rt_tiles.TILE_BYTES)

    GS_all = [_sphere_millers(zx, qw_star[i]) for i in range(n_star)]
    max_ng = max(int(g.shape[1]) for g in GS_all)
    ng_pad = _bucket_refit_ng(max_ng)
    q_bs = _refit_q_batch_size(
        n_star, nk, nb, n_mu, rank, ng_pad, mesh_xy, room_bytes=_refit_room_bytes)

    r_width_target = max(int(r1) - int(r0) for r0, r1 in rst["r_chunk_ranges"])
    r_carrier_target = -(-r_width_target // ndev) * ndev
    accum_fn = _refit_gflat_accum_kernel(
        mesh_xy, fft_grid_t, n_mu_padded, r_width_target, ng_pad, plan_3d, tile_bytes,
    )
    take_k_fn = _refit_take_k_fn()
    row_idx_fn = _refit_row_index_fn()
    xf_to_x4_fn = _refit_xf_to_x4_fn(nk, nb, n_mu)
    zeros_gflat_fn = _refit_zeros_gflat_fn(mesh_xy, n_mu_padded, ng_pad)
    stack_axis0_fn = _refit_stack_axis0_fn()
    concat_axis1_fn = _refit_concat_axis1_fn()
    add_z_fn = _refit_add_donate_fn()

    from common.progress import LoopProgress
    V_star = [None] * n_star
    with LoopProgress(n_star, title="ISDF V_Q refit", item_name="Q-point",
                      quiet_single=True) as refit_prog:
        for b0 in range(0, n_star, q_bs):
            b1 = min(b0 + q_bs, n_star)
            b_q = b1 - b0
            qw_batch = qw_star[b0:b1]
            j_devs = [device_put_process_local(np.int32(j), rep) for j in range(b_q)]

            if m_leg == "stored":
                kqs_batch_np = np.stack([
                    np.array([int(rst["sym"].find_qpoint_index(k_frac - qw_batch[j]))
                              for k_frac in rst["k_frac"]], dtype=np.int32)
                    for j in range(b_q)
                ], axis=0)
                kqs_stack_dev = device_put_process_local(kqs_batch_np, rep)
                psi_m_all = take_k_fn(psi_dev, kqs_stack_dev)
                psi_m_batch = [row_idx_fn(psi_m_all, j_devs[j]) for j in range(b_q)]
                c_m_stack = None
                del psi_m_all
            else:
                from bandstructure.bse_setup import compute_wfns_fi
                qm_all = (rst["k_frac"][None, :, :] - qw_batch[:, None, :]).reshape(-1, 3)
                qm_uniq, qm_inv = _dedup_frac_mod1(qm_all)
                bundle = compute_wfns_fi(
                    ctilde=rst["ctilde"], B_at_mu=rst["B_at_mu"],
                    enk_sigma=rst["enk_sigma"], kgrid_co=rst["kgrid_co"],
                    band_window_fi=(0, nb), mesh_xy=mesh_xy, q_list=qm_uniq,
                    return_coeffs=True, n_mu_out=n_mu,
                    room_bytes=_refit_room_bytes)
                psi_u = jnp.asarray(bundle.psi_rmu_Y)
                c_u = jnp.asarray(bundle.coeffs_fi)
                qm_inv_dev = device_put_process_local(
                    qm_inv.reshape(b_q, nk).astype(np.int32), rep)
                psi_m_all = take_k_fn(psi_u, qm_inv_dev)
                c_m_stack = take_k_fn(c_u, qm_inv_dev)
                psi_m_batch = [row_idx_fn(psi_m_all, j_devs[j]) for j in range(b_q)]
                del bundle, psi_u, c_u, psi_m_all, qm_inv_dev
                kqs_stack_dev = None

            X4_batch, B_batch, sph_dev_batch, qw_dev_batch, gflat_batch = [], [], [], [], []
            for j in range(b_q):
                Xf = x_face(psi_m_batch[j], psi_dev)
                X4_batch.append(xf_to_x4_fn(Xf))
                B_batch.append(_factor_c_q_face(
                    gram(Xf), mesh_xy, n_mu_logical, zeta_rcond=float(rcond),
                    room_bytes=_refit_room_bytes))
                del Xf
                GS_j = GS_all[b0 + j]
                c_sph_j, valid_j = _pad_refit_sphere_idx(flat_idx(zx, GS_j), ng_pad, plan_3d)
                sph_dev_batch.append((
                    device_put_process_local(c_sph_j, rep),
                    device_put_process_local(valid_j, rep),
                ))
                qw_dev_batch.append(
                    device_put_process_local(np.asarray(qw_batch[j], dtype=np.float64), rep)
                )
                gflat_batch.append(zeros_gflat_fn())
            del psi_m_batch
            X4_stack = stack_axis0_fn(tuple(X4_batch))
            del X4_batch

            # Inverted outer loop: ONE coarse-WFN r-chunk FFT sweep serves all b_q tiles.
            receipt = {} if not np.isfinite(rst["galerkin_rel"]) else None
            for r0, r1, basis_chunk, psi_parts in iter_galerkin_rchunks(
                    rst["psi_source"], rst["basis"], rst["meta"], mesh_xy,
                    r_chunk_ranges=rst["r_chunk_ranges"],
                    retained_band_range=rst["window_abs"], receipt=receipt,
                    room_bytes=_refit_room_bytes):
                r_carrier = int(basis_chunk.shape[-1])
                logical_r = int(r1) - int(r0)
                if r_carrier < r_carrier_target:
                    if m_leg != "stored":
                        b_spec = getattr(getattr(basis_chunk, "sharding", None), "spec", None)
                        basis_chunk = _refit_pad_last_axis_fn(
                            mesh_xy,
                            b_spec if isinstance(b_spec, P) else P(None, None, ("y", "x")),
                            int(basis_chunk.ndim), r_carrier, r_carrier_target,
                        )(basis_chunk)
                    padded_parts = []
                    for br, pn in psi_parts:
                        p_spec = getattr(getattr(pn, "sharding", None), "spec", None)
                        pad_psi_fn = _refit_pad_last_axis_fn(
                            mesh_xy,
                            p_spec if isinstance(p_spec, P) else P(None, None, None, ("y", "x")),
                            int(pn.ndim), r_carrier, r_carrier_target,
                        )
                        padded_parts.append((br, pad_psi_fn(pn)))
                    psi_parts = padded_parts
                    r_carrier = r_carrier_target
                if m_leg == "stored":
                    psi_zeta_stored = (
                        psi_parts[0][1] if len(psi_parts) == 1
                        else concat_axis1_fn(tuple(p for _, p in psi_parts))
                    )
                else:
                    psi_zeta_stored = None
                Z_acc_stack = None
                for (b_lo, b_hi), psi_n in psi_parts:
                    n0, n1 = int(b_lo) - zeta_b0, int(b_hi) - zeta_b0
                    n_band = n1 - n0
                    z_batch_fn = _refit_batched_z_kernel(
                        nk, nb, ns, n_mu, rank, n_band, r_carrier,
                        stored=(m_leg == "stored"))
                    x4_sub = _refit_slice_x4_band_fn(n_band)(
                        X4_stack, device_put_process_local(np.int32(n0), rep))
                    if m_leg == "stored":
                        contrib = z_batch_fn(
                            kqs_stack_dev, psi_zeta_stored, psi_n, x4_sub)
                    else:
                        contrib = z_batch_fn(
                            c_m_stack, basis_chunk, psi_n, x4_sub)
                    Z_acc_stack = contrib if Z_acc_stack is None else add_z_fn(Z_acc_stack, contrib)
                if Z_acc_stack is None:
                    raise RuntimeError("refit_vq_batch: empty ζ-window WFN slab")
                r0_dev = device_put_process_local(np.int32(int(r0)), rep)
                rv_dev = device_put_process_local(np.int32(logical_r), rep)
                for j in range(b_q):
                    z_j = row_idx_fn(Z_acc_stack, j_devs[j])
                    zeta_face = apply_zeta(B_batch[j], z_j)
                    zeta_chunk = _pad_refit_zeta_for_gflat(
                        zeta_face, n_mu_padded=n_mu_padded, mesh_xy=mesh_xy,
                        r_len_target=r_width_target, r_valid=rv_dev,
                        n_mu_logical=n_mu)
                    c_sph_dev, valid_dev = sph_dev_batch[j]
                    gflat_batch[j] = accum_fn(
                        zeta_chunk, gflat_batch[j], r0_dev,
                        c_sph_dev, valid_dev, qw_dev_batch[j],
                    )
                    del zeta_face, zeta_chunk
                del basis_chunk, psi_parts, psi_zeta_stored, Z_acc_stack

            if receipt:
                rst["galerkin_rel"], rst["galerkin_rel_zeta"] = (
                    receipt["fh"], receipt["zeta"])
                log_fn(f"  [refit] Galerkin full-r residual {receipt['fh']:.3e} (fH) "
                       f"/ {receipt['zeta']:.3e} (zeta window)")

            for j in range(b_q):
                qw_j = qw_batch[j]
                GS_j = GS_all[b0 + j]
                v_j = (v_kernel(qw_j, GS_j) if v_kernel is not None
                       else v_slab_on_set(zx, qw_j, GS_j))
                v_pad = _pad_refit_v(v_j, ng_pad)
                V_star[b0 + j] = coulomb_gram_gflat(
                    gflat_batch[j], v_pad, mesh_xy=mesh_xy,
                    n_mu_logical=n_mu_logical, n_mu_out=n_mu_out,
                    room_bytes=_refit_room_bytes)
            del X4_stack, B_batch, c_m_stack, kqs_stack_dev, gflat_batch, sph_dev_batch, qw_dev_batch
            refit_prog.step(count=b_q)

    if star_plan is not None:
        import symmetry_maps
        n_tile = int(V_star[0].shape[0])
        n_log = int(star_plan["n_mu_logical"])
        pad_n = n_tile - n_log
        if pad_n > 0:
            perm_pad = np.concatenate([
                star_plan["sym_perm"],
                np.broadcast_to(
                    np.arange(n_log, n_tile, dtype=np.int32)[None, :],
                    (star_plan["sym_perm"].shape[0], pad_n)),
            ], axis=1)
            L_pad = np.pad(star_plan["L_table"], ((0, 0), (0, pad_n), (0, 0)))
        else:
            perm_pad = star_plan["sym_perm"]
            L_pad = star_plan["L_table"]
        V_star_stack = _stack_xy_faces_fn(mesh_xy)(tuple(V_star))
        V_unfolded = symmetry_maps.unfold_isdf_operator(
            V_star_stack,
            irr_idx=star_plan["irr_idx"], sym_idx=star_plan["sym_idx"],
            sym_perm=perm_pad, L_table=L_pad, q_irr_frac=qw_star,
            mesh_xy=mesh_xy, n_sym_spatial=int(star_plan["n_sym_spatial"]),
            trs_rule="conj")
        unstack_fn = _unstack_xy_row_fn(mesh_xy)
        V_uniq = [
            unstack_fn(V_unfolded, device_put_process_local(np.int32(i), rep))
            for i in range(n_u)
        ]
        del V_star_stack, V_unfolded
    else:
        V_uniq = V_star

    log_fn(f"  [refit-batch] {len(q_raw)} Q ({n_u} unique, {n_star} star-unique, "
           f"q_batch={q_bs}): {_time.time() - t0:.1f}s")
    return [V_uniq[int(idx)] for idx in q_inv]


def refit_vq(zx, rst, q_tile_frac, mesh_xy: Mesh, log_fn=log.debug,
             m_leg: str = "htransform", *, n_mu_out=None,
             room_bytes: int | None = None):
    """Ground-truth V at TILE momentum ``q_tile_frac`` via a per-Q ζ refit.

    Tile-momentum labeling matches ``V_qmunu`` / ``eval_vq``: the pair
    density carries conduction at wrap(k − q).  Returns the (n_μ, n_μ)
    complex128 device face at ``P('x','y')`` (Hermitian by construction).
    ``n_mu_out`` names the consumer's padded centroid carrier; by default
    the producer's G-flat carrier is retained. No zeta or V host gather is
    part of this operation.

    ``m_leg``: ``"htransform"`` (production — works at ANY q) or
    ``"stored"`` (on-grid q only: the m-leg is the stored grid ψ at the
    wrapped index — the formulation-null configuration that isolates the
    fit conventions from the htransform representation quality).

    On-grid null: ``refit_vq`` at a coarse q reproduces the stored
    ``V_qmunu[q]`` up to the Galerkin/htransform floor (printed by
    ``refit_prepare``); the driver's refit gate asserts this before any
    off-grid refit number is quoted.
    """
    return refit_vq_batch(
        zx, rst, [q_tile_frac], mesh_xy, log_fn=log_fn,
        m_leg=m_leg, n_mu_out=n_mu_out, room_bytes=room_bytes)[0]
