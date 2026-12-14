"""Nested optical and exterior projection of one stored positive ordered-GW branch.

The partner at -q is a separate input to the ordered response reader. This module
does not infer that branch, select a parent weighting, or register a restart.
"""

from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.units import RYD_TO_EV
from gw.efermi import band_in_occupation_window
from gw.tangential_pencil import _matrix_take_columns, tile_hermitian


@dataclass(frozen=True)
class OrderedOpticalWindow:
    """Positive frequency endpoints in eV, measured in one common electron-energy frame."""

    transfer_ev: float
    particle_end_ev: float
    hole_end_ev: float
    eta_ev: float
    n_centroids: int

    def __post_init__(self):
        energies = (self.transfer_ev, self.particle_end_ev, self.hole_end_ev, self.eta_ev)
        if (
            not np.isfinite(energies).all()
            or self.transfer_ev < 0
            or self.eta_ev <= 0
            or min(self.particle_end_ev, self.hole_end_ev) < self.transfer_ev
        ):
            raise ValueError("Expected finite physical transfer endpoints and positive broadening")
        if (
            isinstance(self.n_centroids, (bool, np.bool_))
            or not isinstance(self.n_centroids, (int, np.integer))
            or self.n_centroids < 1
        ):
            raise ValueError("Expected a positive integral logical centroid count")

    @property
    def cutoff_ev(self):
        return self.transfer_ev + 2 * self.eta_ev

    @property
    def target(self):
        return 3 * self.n_centroids // 2

    @classmethod
    def from_bands(cls, requested_ev, protected_ev, summed_ev, occupations, *, eta_ev, n_centroids):
        """Use the requested optical interval and the actual complete external and internal bands.

        Energies in eV may have any common origin. The protected energies set the
        particle/hole exterior endpoints for the complete Hermitian external block.
        Fractionally occupied intermediates can contribute to both branches.
        """
        w = np.asarray(requested_ev, dtype=float)
        external = np.asarray(protected_ev, dtype=float)
        internal = np.asarray(summed_ev, dtype=float)
        f = np.asarray(occupations, dtype=float)
        if (
            w.shape != (2,)
            or not np.isfinite(w).all()
            or w[1] < w[0]
            or not external.size
            or not np.isfinite(external).all()
            or not internal.size
            or not np.isfinite(internal).all()
            or f.shape != internal.shape
            or not np.isfinite(f).all()
            or np.any((f < 0) | (f > 1))
        ):
            raise ValueError(
                "Expected finite optical interval, external and internal bands, and matching occupations in [0,1]"
            )
        empty = internal[np.asarray(band_in_occupation_window(1 - f))]
        full = internal[np.asarray(band_in_occupation_window(f))]
        electron = w[1] - empty.min() if empty.size else 0.0
        hole = full.max() - w[0] if full.size else 0.0
        transfer = float(max(0.0, electron, hole))
        plus = float(max(transfer, external.max() - empty.min())) if empty.size else transfer
        minus = float(max(transfer, full.max() - external.min())) if full.size else transfer
        return cls(transfer, plus, minus, float(eta_ev), n_centroids)


def exterior_kernel(t, transfer, endpoint, eta):
    """Integral of 1/[(x-t_i-iη)(x-t_j+iη)] on a positive interval, energies in Ry."""
    integral = jnp.log1p((endpoint - transfer) / (transfer - t - 1j * eta))
    return (integral[:, None] - integral.conj()[None, :]) / (t[:, None] - t[None, :] + 2j * eta)


def _whole_prefix(values, limit, *, tolerance, far):
    """Descending eigenvalues of the physical metric. Close a multiplet downwards."""
    e = np.asarray(values, dtype=float)
    if not np.isfinite(e).all() or e[0] < 0 or e[-1] < -far * np.finfo(float).eps * max(1.0, e[0]):
        raise ValueError("Ordered tail Gram is nonfinite or materially indefinite")
    if limit == 0:
        return 0
    if len(e) <= limit:
        return len(e)
    edge = np.maximum(
        tolerance * np.maximum(abs(e[:-1]), abs(e[1:])), far * np.finfo(float).eps * abs(e[0])
    )
    allowed = np.flatnonzero((e[:-1] - e[1:]) > edge) + 1
    below = allowed[allowed <= limit]
    if not below.size:
        raise ValueError("Ordered optical budget cannot retain the first complete Gram multiplet")
    return int(below[-1])


def ordered_gate_factors(positive, conjugated_partner):
    """Express the delivered pair in the native signed held/moment/passivity convention.

    Each input is (b, poles2, active) with the same centroid gauge at q.
    The caller transports the stored -q branch with the native symmetry action
    and supplies its conjugated factor. At a self-partner the same rule applies.
    For c = b/(sqrt(2) Ω) and μ = ±1/Ω, c cᴴ/(z μ - 1) is exactly the
    corresponding positive or negative resolvent term. Zero carrier slots
    stay inert. A checked caller can pass the output to the existing gates.
    """

    def member(data, sign):
        b, poles2, active = data
        inverse = jnp.where(active, jax.lax.rsqrt(jnp.where(active, poles2, 1.0)), 0.0)
        return b * (inverse / jnp.sqrt(2.0))[:, None, :], sign * inverse, active

    plus = member(positive, 1)
    minus = member(conjugated_partner, -1)
    return tuple(jnp.concatenate((a, b), axis=-1) for a, b in zip(plus, minus, strict=True))


def _pad_nulls(g, live):
    """Sort null carrier padding below every physical Gram eigenvector, including genuine nulls."""
    n = int(g.shape[-1])
    scale = jnp.maximum(1.0, jnp.max(jnp.abs(g)))
    spread = 1.0 + jnp.arange(n, dtype=scale.dtype) / float(max(n, 1))
    return g - jnp.diag(jnp.where(live, 0.0, scale * spread))[None]


def _optical_metric(b, t_all, indices, high, transfer, *, matmul, eigh, face):
    valid = jnp.arange(indices.size) < high
    t = jnp.where(valid, t_all[indices], transfer + 1.0)
    far_b = _matrix_take_columns(b, indices[None], face)
    a = far_b * jnp.where(valid, 1 / jnp.sqrt(2 * t), 0)[None, None, :]
    raw = matmul(a, a, transa="C")
    d = t - transfer
    gram = raw / (d[:, None] + d[None, :])[None]
    values, directions = eigh(tile_hermitian(_pad_nulls(gram, valid), face))
    opt_ok = jnp.all(jnp.isfinite(values)) & jnp.all(jnp.isfinite(directions))
    return a, raw, t, values, directions, opt_ok


def _columns(matrix, indices, logical_count, face):
    selected = _matrix_take_columns(matrix, indices[None], face)
    return jnp.where((jnp.arange(indices.size) < logical_count)[None, None, :], selected, 0.0)


def _exterior_metric(raw, t, v, indices, n_complement, limits, *, matmul, eigh, face, both_signs=False):
    transfer, plus, minus, eta = limits
    kernel = (exterior_kernel(t, transfer, plus, eta) + exterior_kernel(t, transfer, minus, eta)) / (
        4 * jnp.pi
    )
    if both_signs:
        # The advanced covariance is the conjugate of the retarded kernel.
        # Its average is real PSD. The spatial residue Gram stays complex.
        kernel = kernel.real
    complement = _columns(v, indices, n_complement, face)
    small = matmul(complement, matmul(raw * kernel[None], complement), transa="C")
    values, directions = eigh(
        tile_hermitian(_pad_nulls(small, jnp.arange(indices.size) < n_complement), face)
    )
    ext_ok = jnp.all(jnp.isfinite(values)) & jnp.all(jnp.isfinite(directions))
    return complement, values, directions, ext_ok


_paired_exterior_metric = partial(_exterior_metric, both_signs=True)


def _ritz(
    a, t, v, complement, exterior, optical_indices, extra_indices, n_optical, n_extra, *, matmul, eigh, face
):
    # Both gathers have the final carrier width. Insert the exterior portion after the real optical prefix.
    ranks = jnp.arange(optical_indices.size)
    optical = _columns(v, optical_indices, n_optical, face)
    extra = _matrix_take_columns(exterior, extra_indices[None], face)
    extra = jnp.where(((ranks >= n_optical) & (ranks < n_optical + n_extra))[None, None, :], extra, 0.0)
    union = optical + matmul(complement, extra)
    projected = matmul(union, t[None, :, None] * union, transa="C")
    on = ranks < n_optical + n_extra
    k = int(projected.shape[-1])
    above = 2.0 * (1.0 + jnp.max(t))
    spread_k = 1.0 + jnp.arange(k, dtype=above.dtype) / float(max(k, 1))
    projected = projected + jnp.diag(jnp.where(on, 0.0, above * spread_k))[None]
    energies, rotation = eigh(tile_hermitian(projected, face))
    amplitude = matmul(matmul(a, union), rotation)
    out = amplitude * jnp.sqrt(2 * energies)[:, None, :]
    ritz_ok = (
        jnp.all(jnp.isfinite(energies))
        & jnp.all(jnp.isfinite(rotation))
        & jnp.all(jnp.isfinite(out))
    )
    return out, energies[0], ritz_ok


def _splice(parent, child, low_index, active_index, *, face):
    indices = jnp.clip(jnp.arange(parent.shape[-1]) - low_index, 0, child.shape[-1] - 1)
    high_factor = _matrix_take_columns(child, indices[None], face)
    i = jnp.arange(parent.shape[-1])[None, None, :]
    return (jnp.where(i < low_index, parent, jnp.where(i < active_index, high_factor, 0.0)),)


@lru_cache(maxsize=None)
def _stage(function, mesh, plan, room_key):
    from gw.tangential_execution import face_matmul, face_program

    face = NamedSharding(mesh, P(None, "x", "y"))
    core = partial(function, face=face)
    if plan is not None:
        core = partial(core, matmul=face_matmul(mesh), eigh=plan.batched)
    return face_program(core, mesh, outputs="mixed")


def project_ordered_branch(
    b,
    poles2,
    count,
    window,
    *,
    mesh,
    eigenplan,
    column_extent,
    admit_stage,
    multiplet_tol,
    exterior_metric="retarded",
):
    """Reduce a single native positive parent with the resolved face algebra and explicit memory admission.

    b is complex128 [1, mu_carrier, pole_carrier], face-sharded on mesh x/y,
    and poles2 is its small [1, pole_carrier] table in Ry². The parent has an
    ordered positive active prefix and an independent partner at -q. A caller
    supplies its normal distrib_la eigenplan per carrier, column extent, and
    admit_stage(executable, resident), which accounts for its fully compiled
    device workspace beside the listed live arrays. Every GEMM and eigensolve
    uses the resolved distrib_la face kernels. Only spectra reach the host.
    The returned b and poles2 retain the input carrier and the counted prefix.
    The exterior objective fits retarded amplitudes by default. "retarded_advanced"
    averages the two sign covariances and respects antiunitary changes of frame.
    """
    if (
        b.ndim != 3
        or b.shape[0] != 1
        or poles2.shape != (1, b.shape[-1])
        or b.dtype != jnp.complex128
        or poles2.dtype != jnp.float64
        or isinstance(count, (bool, np.bool_))
        or not isinstance(count, (int, np.integer))
        or count < 0
        or count > b.shape[-1]
        or b.shape[1] < window.n_centroids
        or not np.isfinite(multiplet_tol)
        or multiplet_tol < 0
    ):
        raise ValueError(
            "Expected one native complex128 positive branch and a matching real squared-pole table"
        )
    rep = NamedSharding(mesh, P())
    face = NamedSharding(mesh, P(None, "x", "y"))
    if b.sharding != face:
        raise ValueError("Ordered tail input factor must already be on the constructor x/y face")
    if exterior_metric not in ("retarded", "retarded_advanced"):
        raise ValueError("Expected retarded or retarded_advanced exterior metric")
    from common.collectives import device_put_process_local, device_put_process_local_cached
    all_poles = np.asarray(jax.device_get(device_put_process_local(poles2, rep)))[0]
    t2 = all_poles[:count]
    if np.any(~np.isfinite(t2)) or np.any(t2 <= 0) or np.any(t2[1:] < t2[:-1]):
        raise ValueError("Ordered tail requires positive sorted finite physical poles")
    low = int(np.searchsorted(t2, (window.cutoff_ev / RYD_TO_EV) ** 2, side="right"))
    info = dict(
        parent_count=int(count),
        copied_low=low,
        optical_cap=window.n_centroids,
        target=window.target,
        exterior_metric=exterior_metric,
    )
    if count <= window.target:
        return b, poles2, int(count), dict(info, delivered_count=int(count), projected=False)
    if low > window.n_centroids:
        raise ValueError("Copied low poles exhaust the signed optical capacity")
    high = int(count - low)

    def extent(physical):
        padded = int(column_extent(physical))
        if padded < physical or any(padded % int(mesh.shape[axis]) for axis in ("x", "y")):
            raise ValueError("Ordered-tail carrier must cover its physical columns and tile both mesh axes")
        return padded

    far = extent(high)

    def execute(function, plan, args, resident):
        from gw.tangential_execution import plan_room

        # Eigh plans deliberately compare equal across rooms. Bind this executable
        # to its own room, as the native constructor does for reduction rounds.
        program = _stage(function, mesh, plan, plan_room(plan))
        executable, run = program.checked(*args).compiled(*args)
        live = {id(array): array for array in (*resident, *args)}
        admit_stage(executable, tuple(live.values()))
        return run(*args)

    def device(value):
        return device_put_process_local(np.asarray(value), rep)

    def device_static(value):
        return device_put_process_local_cached(np.asarray(value), rep)

    limits = device_static(
        np.array([window.transfer_ev, window.particle_end_ev, window.hole_end_ev, window.eta_ev])
        / RYD_TO_EV
    )
    indices = device_static(np.minimum(low + np.arange(far), count - 1))
    t_all = device(np.sqrt(np.maximum(all_poles, 0.0)))
    a, raw, t, opt_values, v, opt_ok = execute(
        _optical_metric, eigenplan(far), (b, t_all, indices, device_static(high), limits[0]), (b, poles2)
    )
    opt_vals_h, opt_ok_h = jax.device_get(
        (device_put_process_local(opt_values, rep), device_put_process_local(opt_ok, rep))
    )
    if not bool(np.asarray(opt_ok_h)) or not np.isfinite(opt_vals_h).all():
        raise ValueError("Ordered tail optical eigensolve returned nonfinite eigenpairs")
    spectrum = np.asarray(opt_vals_h)[0, ::-1][:high]
    optical = _whole_prefix(spectrum, window.n_centroids - low, tolerance=multiplet_tol, far=far)
    physical_comp = high - optical
    comp = extent(physical_comp)
    ci = device_static(np.clip(far - 1 - optical - np.arange(comp), 0, far - 1))
    complement, ext_values, ev, ext_ok = execute(
        _paired_exterior_metric if exterior_metric == "retarded_advanced" else _exterior_metric,
        eigenplan(comp),
        (raw, t, v, ci, device_static(physical_comp), limits),
        (b, poles2, a, raw, t, v),
    )
    del raw, opt_values
    ext_vals_h, ext_ok_h = jax.device_get(
        (device_put_process_local(ext_values, rep), device_put_process_local(ext_ok, rep))
    )
    if not bool(np.asarray(ext_ok_h)) or not np.isfinite(ext_vals_h).all():
        raise ValueError("Ordered tail exterior eigensolve returned nonfinite eigenpairs")
    spectrum = np.asarray(ext_vals_h)[0, ::-1][:physical_comp]
    extra = _whole_prefix(spectrum, window.target - window.n_centroids, tolerance=multiplet_tol, far=far)
    kept = extent(optical + extra)
    oi = device_static(np.maximum(0, far - 1 - np.arange(kept)))
    ei = device_static(np.clip(comp - 1 - (np.arange(kept) - optical), 0, comp - 1))
    out, energies, ritz_ok = execute(
        _ritz,
        eigenplan(kept),
        (a, t, v, complement, ev, oi, ei, device_static(optical), device_static(extra)),
        (b, poles2, a, t, v, complement, ev),
    )
    del a, v, complement, ev, ext_values
    total = low + optical + extra
    energies_h, ritz_ok_h = jax.device_get(
        (device_put_process_local(energies, rep), device_put_process_local(ritz_ok, rep))
    )
    new_e = np.asarray(energies_h)[: optical + extra]
    if (
        not bool(np.asarray(ritz_ok_h))
        or not np.isfinite(new_e).all()
        or new_e.min() < np.sqrt(t2[low]) * (1.0 - 1.0e-10)
    ):
        raise ValueError("Ordered far Ritz frequencies or factors left the physical positive support")
    (result,) = execute(_splice, None, (b, out, device_static(low), device_static(total)), (b, out, poles2))
    sentinels = np.ones(poles2.shape, dtype=np.float64)
    sentinels[0, :low] = t2[:low]
    sentinels[0, low:total] = new_e**2
    return (
        result,
        device(sentinels),
        total,
        dict(info, projected=True, optical_far=optical, exterior_far=extra, delivered_count=total),
    )
