"""Inputs of the packed static photon Gamma-cell completion.

``bispinor_gw = full_static_cohsex`` completes the ``q = Gamma, G = 0`` slot
of the packed sixteen-block V and W (``gw.head_correction.
complete_static_slab_photon_q0``) from one bounded response

    ``R(q) = q_a H_a(sigma_H) + q_a q_b S_ab``

that this module assembles.  Its content, by declaration:

* present: the charge CC ``q^2`` head ``S^{00}`` from the incumbent scalar
  producer (:func:`gw.qsgw_head.build_dft_head_response` at ``omega = 0``),
  the charge one-leg wings ``Y^{0}``/``Z^{0}`` that fold it through the
  packed body, and the Hall CT/TC ``q^1`` term generated structurally from
  ``sigma_H`` (:func:`gw.head_correction.static_hall_linear_response`);
* omitted by model: the current ``q^2`` response (TT, CT/TC), the current
  wings, the uniform static current response ``tt_q0`` (zero by gauge
  invariance for an insulator), the diamagnetic/contact terms and the
  negative-energy (complement-space) closure.  They are never stored as
  accidental zeros of a larger schema; ``S_direct`` has charge support only.

The Hall term is optional.  ``sigma_H`` comes from the immutable artifact
written by ``get_dipole_mtxels --static-gauge-hall-only`` when the deck's
``static_gauge_hall_file`` exists and authenticates against the run's WFN,
band manifold, k-count and the charge carrier's velocity operator
(``GATE static_gauge_hall_operator``); when the file is absent ``sigma_H = 0`` and
``hall_source`` says so.  For a Chern-trivial insulator the static Hall
coefficient is exactly zero in the converged limit (it is the occupied
Berry-curvature sum, i.e. a Chern number), so the absent-artifact default is
the exact answer for the systems this mode admits.

This module owns no WFN load, symmetry unfold, current, FFT, body-response
or packing implementation.  It composes the existing routines and retains
only O(N_mu) wing carriers.  The record it issues is sealed: only the
producer below can construct it, so a fabricated response cannot reach the
completion.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local
from gw.photon_layout import PhotonBasisLayout, pack_photon_channel_vectors


_PRODUCER_TOKEN = object()
HALL_SOURCE_NONE = "none: sigma_H = 0 (no static_gauge_hall_file)"


@dataclass(frozen=True)
class _ParentCurrentFace:
    """Compact parent-k diagonal current carrier for ``fermi_dirac_current_drude``.

    Holds ``j^A = psi^dagger alpha_A psi`` strictly on irreducible parent k
    (``n_parent``) without unfolding to the full Brillouin zone, while
    supporting band/k-mask scaling (``face * live[:, None, :]``) used by
    ``gw.response_bank`` before contracting the ``q = 0`` Drude sum.
    """

    face: jax.Array            # left: (n_parent, 3, mu_packed, nb); right: (n_parent, nb, 3, mu_packed)
    plan: object               # CentroidKUnfoldPlan
    basis: object              # PackedCentroidBasis | None
    layout: PhotonBasisLayout
    side: str                  # "left" | "right"
    mask: jax.Array | None = None  # optional (nk_full, nb) band/k weight mask

    @property
    def ndim(self) -> int:
        return 3

    @property
    def dtype(self):
        return self.face.dtype

    @property
    def shape(self) -> tuple[int, int, int]:
        nk = int(self.plan.n_full)
        packed = int(self.layout.packed_extent)
        if self.side == "left":
            return (nk, packed, int(self.face.shape[3]))
        return (nk, int(self.face.shape[1]), packed)

    def _apply_mask(self, other) -> "_ParentCurrentFace":
        arr = jnp.asarray(other)
        nk = int(self.plan.n_full)
        nb = int(self.face.shape[3] if self.side == "left" else self.face.shape[1])
        if arr.ndim == 0:
            m = jnp.broadcast_to(arr, (nk, nb))
        elif self.side == "left" and arr.ndim == 3 and arr.shape == (nk, 1, nb):
            m = arr[:, 0, :]
        elif self.side == "right" and arr.ndim == 3 and arr.shape == (nk, nb, 1):
            m = arr[:, :, 0]
        else:
            raise ValueError(
                "GATE photon_contact_current: parent current carrier mask must "
                f"broadcast over centroid axis; got {tuple(arr.shape)} for {self.side}")
        combined = m if self.mask is None else self.mask * m
        return _ParentCurrentFace(
            face=self.face, plan=self.plan, basis=self.basis,
            layout=self.layout, side=self.side, mask=combined)

    def __mul__(self, other) -> "_ParentCurrentFace":
        return self._apply_mask(other)

    def __rmul__(self, other) -> "_ParentCurrentFace":
        return self._apply_mask(other)


def fermi_dirac_current_drude(current_faces, occupation_state, *,
                              state_capacity, cell_volume, kweights, mesh_xy):
    r"""Return centroid-resolved D from the bank's diagonal current densities.

    Implements ``D_mu,nu = C/Omega sum_kn w_k (-f'_kn)
    j_kn(mu) conj(j_kn(nu))``, with ``-f'=f(1-f)/kT``. The packed
    centroid axis includes the current component. Charge slots must be zero.
    This body contact is built once per bank; it is not a head update.

    Parameters
    ----------
    current_faces : tuple of jax.Array or _ParentCurrentFace
        Diagonal transition densities at the same endpoints as the stream:
        ``[k,mu,band]`` at ``P(None,'x','y')`` and ``[k,band,nu]`` at
        ``P(None,'x','y')``, or the parent-k carriers issued by
        :func:`photon_diagonal_current_faces` (contracted directly on
        ``N_kir`` parents and rotated by operation class without unfolding
        ``j^A`` to the full BZ).
    occupation_state : OccupationState
        The bank's FD occupations and smearing width in Ry.
    state_capacity : float
        Physical occupancy per normalized state from the WFN loader.
    cell_volume : float
        Cell volume in bohr cubed.
    kweights : array_like
        Normalized full-BZ weights ``[k]``; uniform grid uses ``1/Nk``.
    mesh_xy : Mesh
        Named x/y mesh. The result is complex ``[mu,nu]`` at ``P('x','y')``.
    """
    if occupation_state.smearing_family != "fd":
        raise ValueError("GATE photon_contact_fd: TT metal contact requires FD state")
    width = float(occupation_state.smearing_width_ry)
    capacity, volume = float(state_capacity), float(cell_volume)
    left, right = current_faces
    f = jnp.asarray(occupation_state.f_kn)
    weights = np.asarray(kweights, dtype=np.float64)
    if (left.ndim != 3 or right.ndim != 3
            or (left.shape[0], left.shape[2]) != f.shape
            or right.shape[:2] != f.shape):
        raise ValueError("GATE photon_contact_current: want diagonal current faces [k,mu,n], [k,n,nu]")
    if (not np.isfinite([width, capacity, volume]).all()
            or min(width, capacity, volume) <= 0
            or weights.shape != (f.shape[0],) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("GATE photon_contact_state: invalid FD scale, volume or k weights")
    weight = (capacity / volume) * jnp.asarray(weights)[:, None] * f * (1-f) / width
    if isinstance(left, _ParentCurrentFace) or isinstance(right, _ParentCurrentFace):
        if (not isinstance(left, _ParentCurrentFace)
                or not isinstance(right, _ParentCurrentFace)
                or left.side != "left" or right.side != "right"
                or left.plan is not right.plan or left.layout != right.layout):
            raise ValueError("GATE photon_contact_current: mismatched parent current carriers")
        if left.mask is not None:
            weight = weight * left.mask
        if right.mask is not None:
            weight = weight * jnp.conj(right.mask)
        return _drude_from_parent_faces(left, right, weight, mesh_xy)
    return _drude_contract(mesh_xy)(left, right, weight)


def _drude_from_parent_faces(left: _ParentCurrentFace, right: _ParentCurrentFace,
                             weight: jax.Array, mesh_xy: Mesh) -> jax.Array:
    """Contract ``q = 0`` TT Drude matrix directly on irreducible parents + op classes."""
    from gw.photon_layout import pack_photon_response_tiles

    plan = left.plan
    irr = np.asarray(plan.irr_idx, dtype=np.int32)
    sym_rows = np.asarray(plan.sym_idx, dtype=np.int32)
    n_parent = int(plan.n_parent)
    n_sym_spatial = int(plan.n_sym_spatial)
    ops, class_of_row = np.unique(sym_rows, return_inverse=True)
    ops = ops.astype(np.int32)
    class_of_row = class_of_row.astype(np.int32)
    n_cls = int(ops.size)
    anti = (ops >= n_sym_spatial)
    local_perm = np.asarray(plan.centroid_local_perm, dtype=np.int32)[ops]
    if np.any(local_perm < 0):
        raise ValueError(
            "fermi_dirac_current_drude: selected operation row has no centroid action.")
    R_ops = np.asarray(
        plan.sym.cartesian_action(ops, axial=False, time_odd=True),
        dtype=np.float64)                                      # (C, 3, 3)

    counts = np.zeros((n_cls, n_parent), dtype=np.float64)
    np.add.at(counts, (class_of_row, irr), 1.0)
    parent_rep_row = np.zeros(n_parent, dtype=np.int32)
    parent_used = np.zeros(n_parent, dtype=bool)
    for p in range(n_parent):
        hits = np.flatnonzero(irr == p)
        if hits.size:
            parent_rep_row[p] = int(hits[0])
            parent_used[p] = True
    rep_row_of_k = parent_rep_row[irr]

    # Group parents by identical per-class multiplicity signature so each group
    # flushes through the C operations once (typically 1..7 distinct star types).
    groups: dict[tuple[int, ...], list[int]] = {}
    for p in range(n_parent):
        sig = tuple(int(v) for v in counts[:, p])
        groups.setdefault(sig, []).append(p)
    p_order = np.empty(n_parent, dtype=np.int32)
    is_group_end = np.zeros(n_parent, dtype=bool)
    flush_counts = np.zeros((n_parent, n_cls), dtype=np.float64)
    pos = 0
    for members in groups.values():
        for p in members:
            p_order[pos] = p
            pos += 1
        is_group_end[pos - 1] = True
        flush_counts[pos - 1] = counts[:, members[0]]

    rep_sh = NamedSharding(mesh_xy, P())
    stage = lambda a: device_put_process_local(np.ascontiguousarray(a), rep_sh)
    D_tt = _drude_parent_contract(mesh_xy)(
        left.face, right.face, weight,
        stage(irr), stage(class_of_row), stage(anti),
        stage(local_perm), stage(R_ops),
        stage(parent_rep_row), stage(parent_used), stage(rep_row_of_k),
        stage(p_order), stage(is_group_end), stage(flush_counts),
    )                                                          # (9, mu_packed, mu_packed)
    if left.basis is not None:
        D_tt = left.basis.unpack_operator(D_tt, spec=P(None, "x", "y"))
    tiles = {
        (A + 1, B + 1): D_tt[A * 3 + B : A * 3 + B + 1]
        for A in range(3) for B in range(3)
    }
    return pack_photon_response_tiles(tiles, 1, left.layout, mesh_xy)[0]


@lru_cache(maxsize=8)
def _drude_parent_contract(mesh_xy):
    """Contract TT Drude ``(9, mu, nu)`` at ``P(None,'x','y')`` from parent-k current faces.

    For star-invariant real weights (every physical FD occupation table),
    runs exactly ``N_kir`` parent GEMMs and applies the polar Cartesian
    rotation + shard-local centroid pullback once per distinct star group.
    Non-star-invariant or complex weights fall back cleanly to a class scan
    that still never unfolds ``j^A`` to the full BZ.
    """
    from jax import shard_map

    def _body(j_L, j_R, weight, irr, class_of_row, anti, local_perm, R_ops,
              parent_rep_row, parent_used, rep_row_of_k,
              p_order, is_group_end, flush_counts):
        # j_L: (n_parent, 3, mu_x, nb), j_R: (n_parent, nb, 3, mu_y), weight: (nk_full, nb)
        n_parent = j_L.shape[0]
        n_cls = R_ops.shape[0]
        mu_x = j_L.shape[2]
        mu_y = j_R.shape[3]
        x0 = jax.lax.axis_index("x") * mu_x
        y0 = jax.lax.axis_index("y") * mu_y
        perm_x = jax.lax.dynamic_slice_in_dim(local_perm, x0, mu_x, axis=1)  # (C, mu_x)
        perm_y = jax.lax.dynamic_slice_in_dim(local_perm, y0, mu_y, axis=1)  # (C, mu_y)
        out_dtype = jnp.result_type(j_L.dtype, j_R.dtype, weight.dtype, jnp.complex128)
        zero_mat = jnp.zeros((3, 3, mu_x, mu_y), dtype=out_dtype)

        def _apply_class_ops(M_cur, cnt_vec):
            def _add_op(acc, item):
                cnt_c, is_anti, px, py, Rc = item
                M_op = jnp.where(is_anti, jnp.conj(M_cur), M_cur)
                M_perm = jnp.take(jnp.take(M_op, px, axis=2), py, axis=3)
                rot = jnp.einsum("Aa,Bb,abmv->ABmv", Rc, Rc, M_perm)
                return acc + cnt_c * rot, None
            acc_delta, _ = jax.lax.scan(
                _add_op, zero_mat, (cnt_vec, anti, perm_x, perm_y, R_ops), unroll=1)
            return acc_delta

        def _star_invariant_branch(_):
            w_par = jnp.where(parent_used[:, None], jnp.real(weight[parent_rep_row]), 0.0)

            def _step(carry, item):
                D_acc, M_cur = carry
                p, flush_now, cnt_vec = item
                M_cur = M_cur + jnp.einsum(
                    "amn,n,nbv->abmv", j_L[p], w_par[p], j_R[p].conj())

                def _do_flush(args):
                    d_in, m_in = args
                    return d_in + _apply_class_ops(m_in, cnt_vec), zero_mat

                D_acc, M_cur = jax.lax.cond(
                    flush_now, _do_flush, lambda args: args, (D_acc, M_cur))
                return (D_acc, M_cur), None

            (D_out, _), _ = jax.lax.scan(
                _step, (zero_mat, zero_mat),
                (p_order, is_group_end, flush_counts), unroll=1)
            return D_out

        def _general_branch(_):
            w_eff = jnp.where(anti[class_of_row][:, None], jnp.conj(weight), weight)
            W_cp = jnp.zeros(
                (n_cls, n_parent, weight.shape[1]), dtype=out_dtype
            ).at[class_of_row, irr].add(w_eff)

            def _cls_step(D_acc, item):
                W_c, is_anti, px, py, Rc = item

                def _par_step(M_c, p_idx):
                    return M_c + jnp.einsum(
                        "amn,n,nbv->abmv", j_L[p_idx], W_c[p_idx], j_R[p_idx].conj()), None

                M_c, _ = jax.lax.scan(
                    _par_step, zero_mat, jnp.arange(n_parent, dtype=jnp.int32), unroll=1)
                M_op = jnp.where(is_anti, jnp.conj(M_c), M_c)
                M_perm = jnp.take(jnp.take(M_op, px, axis=2), py, axis=3)
                rot = jnp.einsum("Aa,Bb,abmv->ABmv", Rc, Rc, M_perm)
                return D_acc + rot, None

            D_out, _ = jax.lax.scan(
                _cls_step, zero_mat, (W_cp, anti, perm_x, perm_y, R_ops), unroll=1)
            return D_out

        tol = 1e-13 * (1.0 + jnp.abs(weight))
        is_star_inv = (
            jnp.all(jnp.abs(weight - weight[rep_row_of_k]) <= tol)
            & jnp.all(jnp.abs(jnp.imag(weight)) <= tol)
        )
        D_tt = jax.lax.cond(is_star_inv, _star_invariant_branch, _general_branch, None)
        return D_tt.reshape(9, mu_x, mu_y)

    in_specs = (
        P(None, None, "x", None), P(None, None, None, "y"), P(),
        P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(),
    )
    return jax.jit(shard_map(
        _body, mesh=mesh_xy, in_specs=in_specs,
        out_specs=P(None, "x", "y"), check_vma=False))


@lru_cache(maxsize=8)
def _drude_contract(mesh_xy):
    """sum_kn l[k,m,n] w[k,n] conj(r[k,n,v]) at P('x','y'): one program per mesh, built at every SC map.

    Replicate only the band axis of these O(k*n*mu) carriers. Every
    quadratic output remains tiled over BOTH mesh axes throughout.
    """
    from jax import shard_map
    return jax.jit(shard_map(
        lambda l, r, w: jnp.einsum("kmn,kn,knv->mv", l, w, r.conj()),
        mesh=mesh_xy, in_specs=(P(None, "x", None), P(None, None, "y"), P()),
        out_specs=P("x", "y"), check_vma=False))


def photon_diagonal_current_faces(vertex, *, mesh_xy, layout, wfn_layout="face"):
    """Contract psi-dagger J psi at each centroid of the stream endpoints.

    ``vertex`` is ``prepare_photon_carriers``'s endpoints.  The current
    density ``j^A = psi^dagger alpha_A psi`` is formed on the current
    family's raw parents.  When a k-unfold plan is present, the compact
    parent-k carriers are returned directly (no full-BZ unfold of ``j^A``)
    for exact parent-k + operation-class contraction in
    :func:`fermi_dirac_current_drude`.  Without a plan, the canonical packed
    ``[k, mu, band]`` and ``[k, band, nu]`` arrays are returned directly.
    """
    from common.wfn_layout import psi_specs
    from gw.photon_layout import pack_photon_faces

    families = vertex.families
    plan = families.plans[1]
    nmu_spec, mun_spec = psi_specs(wfn_layout)
    currents = _current_density_program(mesh_xy, mun_spec, nmu_spec)
    left, right = currents(vertex.mun[1], vertex.nmu[1])
    basis = families.bases[1] if families.bases is not None else None
    if plan is not None:
        return (
            _ParentCurrentFace(face=left, plan=plan, basis=basis,
                               layout=layout, side="left"),
            _ParentCurrentFace(face=right, plan=plan, basis=basis,
                               layout=layout, side="right"),
        )
    if basis is not None:
        left = basis.unpack_axis(left, 2, spec=mun_spec)
        right = basis.unpack_axis(right, 3, spec=nmu_spec)
    def zero(face, axis, spec):
        # The charge channel carries no current: an exact-zero face.
        shape = face.shape[:axis] + (1, layout.carrier_extent(0)) + face.shape[axis+2:]
        return jnp.zeros(shape, face.dtype, device=NamedSharding(mesh_xy, spec))
    faces_mun = (zero(left, 1, mun_spec),) + tuple(left[:, A:A+1] for A in range(3))
    faces_nmu = (zero(right, 2, nmu_spec),) + tuple(right[:, :, A:A+1] for A in range(3))
    left = pack_photon_faces(faces_mun, layout, mesh_xy, orientation="mun",
                             wfn_layout=wfn_layout)[:, 0]
    right = pack_photon_faces(faces_nmu, layout, mesh_xy, orientation="nmu",
                              wfn_layout=wfn_layout)[:, :, 0]
    return left, right


@lru_cache(maxsize=8)
def _current_density_program(mesh_xy, mun_spec, nmu_spec):
    """psi^dagger alpha_A psi on both parent endpoint faces: one program per layout.

    The contact is built at every SC map; a program built per call was
    traced and lowered again each map.
    """
    from functools import partial
    from common.gamma_matrices import gamma_apply, gamma_perm_phase
    from jax import shard_map
    from gw.photon_layout import TRANSVERSE

    def density(face, spin_axis):
        return jnp.stack([jnp.sum(jnp.conj(face) * gamma_apply(
            face, *gamma_perm_phase(A), axis=spin_axis), axis=spin_axis)
            for A in TRANSVERSE], axis=spin_axis)

    @partial(shard_map, mesh=mesh_xy, in_specs=(mun_spec, nmu_spec),
             out_specs=(mun_spec, nmu_spec), check_vma=False)
    def currents(mun, nmu):
        return density(mun, 1), density(nmu, 2)
    return jax.jit(currents)


def _canonical_wfn_sha256(value) -> str:
    value = str(value).strip()
    if (len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(
            "static photon head WFN identifier must be 64 lowercase hex")
    return value


@dataclass(frozen=True)
class StaticPhotonHeadResponse:
    r"""Inputs for ``R(q)=q_a H_a(sigma_H)+q_a q_b S_ab``.

    ``S_direct`` and the wings have charge support only.  The Hall tensor is
    intentionally not stored: :func:`gw.head_correction.
    static_hall_linear_response` constructs it from ``sigma_H`` at the
    numerical kernel that consumes it.  ``hall_source`` records where
    ``sigma_H`` came from (the authenticated artifact path, or
    :data:`HALL_SOURCE_NONE`).
    """

    layout: PhotonBasisLayout
    S_direct: jax.Array               # (2,2,4,4), replicated charge CC
    sigma_H: jax.Array                # (3,), replicated real bohr^-1
    hall_source: str
    Y_x: jax.Array                    # (2,4,Npacked), P(None,None,'x')
    Z_y: jax.Array                    # (2,Npacked,4), P(None,'y',None)
    ward_residual: float
    hermiticity_residual: float
    wing_reciprocity_residual: float
    _producer_token: object

    def __post_init__(self) -> None:
        if self._producer_token is not _PRODUCER_TOKEN:
            raise TypeError(
                "StaticPhotonHeadResponse is issued only by "
                "build_static_photon_head_response")


def _same_mesh_sharding(array, mesh: Mesh, spec: P) -> bool:
    sharding = getattr(array, "sharding", None)
    return (
        isinstance(sharding, NamedSharding)
        and tuple(sharding.mesh.axis_names) == tuple(mesh.axis_names)
        and np.array_equal(sharding.mesh.devices, mesh.devices)
        and sharding.is_equivalent_to(NamedSharding(mesh, spec), array.ndim)
    )


def require_static_photon_head_response(
    response: StaticPhotonHeadResponse, mesh_xy: Mesh,
) -> StaticPhotonHeadResponse:
    """Check the bounded model's support, dtype and sharding."""
    if not isinstance(response, StaticPhotonHeadResponse):
        raise TypeError(
            "the packed static photon completion requires "
            f"StaticPhotonHeadResponse; got {type(response).__name__}")
    response.layout.assert_mesh(mesh_xy)

    n_packed = int(response.layout.packed_extent)
    arrays = (
        (response.S_direct, "S_direct", (2, 2, 4, 4), np.complex128, P()),
        (response.sigma_H, "sigma_H", (3,), np.float64, P()),
        (response.Y_x, "Y_x", (2, 4, n_packed), np.complex128,
         P(None, None, "x")),
        (response.Z_y, "Z_y", (2, n_packed, 4), np.complex128,
         P(None, "y", None)),
    )
    for array, name, shape, dtype, spec in arrays:
        if tuple(array.shape) != shape:
            raise ValueError(f"{name} shape {array.shape} != {shape}")
        if np.dtype(array.dtype) != np.dtype(dtype):
            raise TypeError(f"{name} dtype {array.dtype} != {np.dtype(dtype)}")
        if not _same_mesh_sharding(array, mesh_xy, spec):
            raise ValueError(f"{name} must have production sharding {spec}")

    S = np.asarray(jax.device_get(response.S_direct))
    sigma = np.asarray(jax.device_get(response.sigma_H))
    if not np.all(np.isfinite(sigma)):
        raise ValueError("static photon head sigma_H is not finite")
    if np.any(S[:, :, 0, 1:] != 0.0) or np.any(S[:, :, 1:, :] != 0.0):
        raise ValueError("static photon head S has non-charge support")
    from gw.head_correction import static_gauge_tensor_residuals
    structural_ward, structural_hermiticity = (
        static_gauge_tensor_residuals(S))
    residuals = np.asarray((
        response.ward_residual, response.hermiticity_residual,
        response.wing_reciprocity_residual,
        structural_ward, structural_hermiticity), dtype=np.float64)
    if np.any(~np.isfinite(residuals)) or np.any(residuals < 0.0):
        raise ValueError("static photon head response has invalid residuals")
    if max(response.ward_residual, structural_ward) > 1.0e-8:
        raise ValueError(
            "static photon head response violates the static Ward gate")
    if max(response.hermiticity_residual,
           structural_hermiticity) > 1.0e-10:
        raise ValueError(
            "static photon head response violates the Hermiticity gate")
    if response.wing_reciprocity_residual > 1.0e-10:
        raise ValueError(
            "static photon head response violates wing reciprocity")
    return response


def _replicated(value, mesh: Mesh, *, dtype):
    return device_put_process_local(
        np.asarray(value, dtype=dtype), NamedSharding(mesh, P()))


def _channel_zeros(nq: int, extent: int, mesh: Mesh, axis: str):
    return device_put_process_local(
        np.zeros((int(nq), int(extent)), dtype=np.complex128),
        NamedSharding(mesh, P(None, axis)))


def build_static_photon_head_response(
    wfns,
    *,
    input_dir: str,
    mesh: Mesh,
    wfn,
    meta,
    config,
    layout: PhotonBasisLayout,
    hall_transaction=None,
    wfn_fingerprint_binding=None,
) -> StaticPhotonHeadResponse:
    r"""Compose the charge CC head, its wings and the optional Hall term.

    The scalar response is evaluated once by
    :func:`gw.qsgw_head.build_dft_head_response` at ``omega = 0``.  Its two
    in-plane velocity rows become the qx/qy derivatives of the charge head
    and charge-only wings.  Three exact-zero transverse vectors are passed to
    the canonical packer; no current wing is inferred.

    ``hall_transaction`` is either ``None`` (``sigma_H = 0``) or the full-BZ
    result of :func:`gw.qsgw_head.static_gauge_hall_transaction`, which must
    name the same WFN identity and band manifold as the charge response.
    """
    from common.parallel_transport import (
        fingerprint_from_binding, wfn_fingerprint)
    from gw.head_correction import (
        canonicalize_static_gauge_q2_tensor,
        static_gauge_tensor_residuals,
    )
    from gw.qsgw_head import (
        StaticGaugeHallTransaction, build_dft_head_response)

    if not isinstance(layout, PhotonBasisLayout):
        raise TypeError(
            "static photon head response requires PhotonBasisLayout")
    layout.assert_mesh(mesh)

    wfn_fp = _canonical_wfn_sha256(
        wfn_fingerprint(wfn)
        if wfn_fingerprint_binding is None
        else fingerprint_from_binding(wfn_fingerprint_binding, wfn))
    start, stop = int(meta.b_id_0), int(meta.b_id_4_chi_user)
    if hall_transaction is None:
        sigma_host = np.zeros(3, dtype=np.float64)
        hall_source = HALL_SOURCE_NONE
    else:
        if not isinstance(hall_transaction, StaticGaugeHallTransaction):
            raise TypeError(
                "static photon head response requires the sealed full-BZ "
                "Hall transaction or None")
        if (int(hall_transaction.band_start),
                int(hall_transaction.band_stop)) != (start, stop):
            raise ValueError(
                "charge and Hall responses use different band manifolds: "
                f"charge=[{start},{stop}), Hall=[{hall_transaction.band_start},"
                f"{hall_transaction.band_stop})")
        if _canonical_wfn_sha256(hall_transaction.wfn_fingerprint) != wfn_fp:
            raise ValueError(
                "charge and Hall responses use different WFN identities")
        # Bind the Hall operator to the live charge carrier: the stamps the
        # loader authenticated must be this deck's dipole.h5 operator.
        from file_io.static_gauge_head import require_hall_operator_stamps
        from gw.qsgw_head import head_hall_operator_stamps
        require_hall_operator_stamps(
            hall_transaction.operator_stamps,
            head_hall_operator_stamps(config, meta=meta),
            source=("Hall transaction operator "
                    f"{hall_transaction.hamiltonian_config_operator_fingerprint}"))
        sigma_host = np.asarray(
            jax.device_get(hall_transaction.sigma_H), dtype=np.float64)
        if sigma_host.shape != (3,) or not np.all(np.isfinite(sigma_host)):
            raise ValueError("Hall transaction has an invalid sigma_H")
        hall_source = (
            f"{hall_transaction.producer_id} "
            f"(operator {hall_transaction.hamiltonian_config_operator_fingerprint})")

    direct = build_dft_head_response(
        wfns, (0.0 + 0.0j,), input_dir=input_dir, mesh=mesh,
        wfn=wfn, meta=meta, config=config,
        wfn_fingerprint_binding=wfn_fingerprint_binding)
    if direct.Y_x is None or direct.Z_y is None:
        raise ValueError("incumbent charge response returned no body wings")
    charge_extent = int(layout.carrier_extent(0))
    if (tuple(direct.Y_x.shape) != (1, 3, charge_extent)
            or tuple(direct.Z_y.shape) != (1, charge_extent, 3)):
        raise ValueError(
            "charge response/layout mismatch: "
            f"Y={direct.Y_x.shape}, Z={direct.Z_y.shape}, "
            f"charge padded extent={charge_extent}")

    charge_y = direct.Y_x[0, :2, :]
    charge_z = jnp.transpose(direct.Z_y[0, :, :2], (1, 0))
    zeros_x = tuple(
        _channel_zeros(2, layout.carrier_extent(A), mesh, "x")
        for A in range(1, 4))
    zeros_y = tuple(
        _channel_zeros(2, layout.carrier_extent(A), mesh, "y")
        for A in range(1, 4))
    Y_x = pack_photon_channel_vectors(
        (charge_y, *zeros_x), layout, mesh, axis_name="x")
    Z_packed_y = pack_photon_channel_vectors(
        (charge_z, *zeros_y), layout, mesh, axis_name="y")
    Z_y = jnp.transpose(Z_packed_y, (0, 2, 1))

    S_host = np.zeros((2, 2, 4, 4), dtype=np.complex128)
    charge_S = np.asarray(
        jax.device_get(direct.S_direct[0, :2, :2]), dtype=np.complex128)
    S_host[:, :, 0, 0] = charge_S
    S_direct = canonicalize_static_gauge_q2_tensor(
        _replicated(S_host, mesh, dtype=np.complex128))
    sigma_H = _replicated(sigma_host, mesh, dtype=np.float64)
    # At static imaginary frequency the Adler--Wiser weight is real, hence
    # the two incumbent wing orientations obey Z[b,mu]=conj(Y[b,mu]).  Move
    # only this O(N_mu) vector to Y sharding for a scalar certificate.
    charge_z_x = device_put_process_local(
        charge_z, NamedSharding(mesh, P(None, "x")))
    wing_delta = jnp.max(jnp.abs(charge_y - jnp.conj(charge_z_x)))
    wing_scale = jnp.maximum(
        jnp.maximum(jnp.max(jnp.abs(charge_y)),
                    jnp.max(jnp.abs(charge_z_x))), 1.0e-300)
    wing_reciprocity = float(
        np.asarray(jax.device_get(wing_delta / wing_scale)))
    ward, hermiticity = static_gauge_tensor_residuals(S_direct)

    response = StaticPhotonHeadResponse(
        layout=layout,
        S_direct=S_direct, sigma_H=sigma_H, hall_source=hall_source,
        Y_x=Y_x, Z_y=Z_y,
        ward_residual=float(ward), hermiticity_residual=float(hermiticity),
        wing_reciprocity_residual=wing_reciprocity,
        _producer_token=_PRODUCER_TOKEN,
    )
    return require_static_photon_head_response(response, mesh)


__all__ = [
    "HALL_SOURCE_NONE",
    "StaticPhotonHeadResponse",
    "build_static_photon_head_response",
    "require_static_photon_head_response",
]
