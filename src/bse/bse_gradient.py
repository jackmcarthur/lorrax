"""Slopes of exciton energies in all that the BSE reads from the GW run, for forces on atoms.

The Tamm-Dancoff energy of excitons ``S`` with weights ``p_S`` that sum to one,

    Omega = sum_S p_S <X_S| eps_c - eps_v + w_x V - W(0) |X_S> ,

is an explicit function of the band energies, of the orbitals at the interpolation points and of ``W(0)``.  The
amplitudes need no slope: each ``X_S`` is an eigenvector, so ``Omega`` feels a change of it in second order.  With
the pair amplitude ``T_S(mu, nu; R)``, the electron at point ``mu``, the hole at ``nu`` and ``R`` between their cells,

    <W> = sum_R sum_(mu nu) W_R(mu, nu) |T(mu, nu; R)|^2 ,      <V> = rho^+ V rho ,

:func:`_direct_program` and :func:`_exchange_program` are these two functions, and JAX differentiates them.  The
slope in ``W`` is minus the *pair distribution*: where electron and hole are, relative to each other.  The solver's
own product runs through device callbacks that have no transpose, so :func:`exciton_gradient` checks that the energy
made here is the eigenvalue the solver found.

``exciton_gradient.h5`` goes to :mod:`gw.forces` (deck key ``gw_density_file``), whose backward pass carries the slopes
to all atoms at once.  The other direction, a GW run that writes how W changes, would need one matrix per atom and
direction.  Deck key: ``exciton_weights``.  Theory: docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod, sqrt

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.log import get_logger
from common.units import RYD_TO_EV

log = get_logger(__name__)

FILE = "exciton_gradient.h5"
#: Largest difference (Ry) between the energy that is differentiated and the solver's.
_ENERGY_ERROR = 1.0e-5
#: Excitons closer than this (Ry) count as one level.
_ONE_LEVEL = 1.0e-4
#: Share of the device budget the pair amplitudes of one exciton may take, with their slopes.
_TILE_SHARE = 0.15

_X = P("x", "y", None)                                              # (c, v, k)
_AT_X, _AT_Y = P(None, None, None, "x"), P(None, None, None, "y")   # orbitals (k, n, s, point), all bands
_C_AT_Y, _V_AT_X = P(None, "x", None, "y"), P(None, "y", None, "x")  # the same, bands split as well
_FACE, _PAIRS = P("x", "y"), P(None, "x", "y")                      # (point, point), and with R


def _compiled(mesh, local, in_specs, out_specs, **options):
    return jax.jit(shard_map(local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False), **options)


def _all(x, name: str, axis: int):
    return lax.all_gather(x, name, axis=axis, tiled=True)


@lru_cache(maxsize=4)
def _direct_program(mesh, kgrid: tuple, rows: int):
    """``-p <W>`` of one exciton: ``(energy, d/dpsi_c, d/dpsi_v, total + d/dW_R)``, ``rows`` points ``mu`` at a time."""
    from ffi.fft import make_local_kfft_klead
    from lxkit import ordered_psum
    nk = prod(kgrid)
    transform = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="ortho")

    def to_cells(t):
        """Amplitudes per k to amplitudes per lattice vector.  The matrix is symmetric: its own transpose."""
        return jax.custom_derivatives.linear_call(
            lambda _, x: transform(x), lambda _, x: transform(x), (), t)

    def energy(psi_c, psi_v, w, x, p):
        t = jnp.einsum("kcsm,cvk->kvsm", psi_c, x)
        t = to_cells(jnp.einsum("kvsm,kvtn->ksmtn", t, jnp.conj(psi_v)))
        return -p / sqrt(nk) * jnp.sum(w[:, None, :, None] * (t.real**2 + t.imag**2))

    def local(p, x, psi_c, psi_v, w_r, total_w):
        x = _all(_all(x, "x", 0), "y", 1)
        n, n_nu = w_r.shape[:2]

        def tile(total, start):                                     # the last one starts early, repeats left out
            first = jnp.minimum(start, n - rows)
            new = first + jnp.arange(rows) >= start
            c = lax.dynamic_slice_in_dim(psi_c, first, rows, axis=3) * new
            w = lax.dynamic_slice_in_dim(w_r, first, rows, axis=0).reshape(rows, n_nu, nk)
            e, (g_c, g_v, g_w) = jax.value_and_grad(energy, argnums=(0, 1, 2))(
                c, psi_v, jnp.moveaxis(w, -1, 0).real, x, p)        # real: W_(-q) = W_q^*

            def add(a, b, axis):
                old = lax.dynamic_slice_in_dim(a, first, rows, axis=axis)
                return lax.dynamic_update_slice_in_dim(a, old + b, first, axis=axis)
            return (total[0] + e, add(total[1], g_c * new, 3), total[2] + g_v, add(total[3], g_w, 1)), None
        start = jnp.zeros((), dtype=jnp.float64), jnp.zeros_like(psi_c), jnp.zeros_like(psi_v), total_w
        (e, g_c, g_v, g_w), _ = lax.scan(tile, start, jnp.arange(0, n, rows), unroll=1)
        return ordered_psum(e, ("x", "y")), ordered_psum(g_c, "y"), ordered_psum(g_v, "x"), g_w
    return _compiled(mesh, local, (P(), _X, _AT_X, _AT_Y, P("x", "y", None, None, None), _PAIRS),
                     (P(), _AT_X, _AT_Y, _PAIRS), donate_argnums=(5,))


@lru_cache(maxsize=2)
def _exchange_program(mesh):
    """``p <V>`` of one exciton: ``(energy, d/dpsi_c, d/dpsi_v)``.

    ``rho(mu) = sum psi_c psi_v^* X`` is made twice, split along either axis of the mesh, each time with the
    orbitals as the direct term leaves their slopes.
    """
    from lxkit import ordered_psum

    def local(p, x, psi_c, psi_v, psi_c_y, psi_v_x, v):
        by_c, by_v = _all(x, "x", 0), _all(x, "y", 1)
        part_x, back_c = jax.vjp(lambda c: jnp.einsum(
            "kcsm,cvk,kvsm->m", c, by_c, jnp.conj(psi_v_x)), psi_c)
        part_y, back_v = jax.vjp(lambda u: jnp.einsum(
            "kcsn,cvk,kvsn->n", psi_c_y, by_v, jnp.conj(u)), psi_v)
        rho_x, rho_y = ordered_psum(part_x, "y"), ordered_psum(part_y, "x")
        u_x = ordered_psum(v @ rho_y, "y")
        u_y = ordered_psum(jnp.conj(v).T @ rho_x, "x")
        energy = p * ordered_psum(jnp.vdot(rho_x, u_x).real, "x")
        # V is Hermitian: d(rho^+ V rho) = 2 Re (V rho)^* . d rho
        return (energy, ordered_psum(back_c(2.0 * p * jnp.conj(u_x))[0], "y"),
                ordered_psum(back_v(2.0 * p * jnp.conj(u_y))[0], "x"))
    return _compiled(mesh, local, (P(), _X, _AT_X, _AT_Y, _C_AT_Y, _V_AT_X, _FACE), (P(), _AT_X, _AT_Y))


def _refuse(data, tda: bool, include_w: bool) -> None:
    why = None
    if not tda or not include_w:
        why = ("full_bse or local_fields", "the Tamm-Dancoff problem with W", "only its energy is written here")
    elif data["densified"]:
        why = ("kgrid_fine", "the k grid of the GW run", "slopes on interpolated orbitals have no way back yet")
    elif data.get("qp_rotation") is not None:
        why = ("qp_rotations_file", "amplitudes between DFT bands", "the forces follow the DFT orbitals")
    if why:
        raise ValueError(f"GATE exciton_gradient: got: exciton_weights with {why[0]}; want: {why[1]}; why: {why[2]}; "
                         "fix: drop one of the two keys.")


def exciton_gradient(data: dict, mesh, amplitudes, energies, weights, *, tda=True, include_w=True) -> dict:
    """The slopes of ``sum_S p_S Omega_S``; ``data`` as loaded, with ``W_R``.

    ``amplitudes`` ``(S, 1, c, v, k)``, ``energies`` (Ry) and ``weights`` of the lowest states.  Returns, with bands of
    the window counted from its lowest,

    * ``density_matrix`` ``(k, m, n)``: ``dOmega = sum P[m, n] <n|dH|m>`` for the one-particle part;
    * ``psi_c``, ``psi_v`` ``(k, band, s, point)``: ``dOmega = 2 Re sum conj(d psi) slope``;
    * ``pairs`` ``(R, mu, nu)``: ``dOmega = - sum_R sum_q e^(2 pi i q R) dW_q(mu, nu) pairs_R(mu, nu)``;
    * ``exchange``, ``direct`` (Ry), and ``virial`` ``(k, band)``: ``Re <psi_n|slope_n>``, which only the same
      orbitals reproduce.
    """
    from common.collectives import gather_to_host
    from common.gpu_utils import device_budget_bytes
    from .bse_head import head_shifted_eps_c
    from .bse_preconditioner import exchange_spin_weight
    _refuse(data, tda, include_w)
    kgrid = tuple(int(data[f"nk{a}"]) for a in "xyz")
    nk, p = prod(kgrid), np.asarray(weights, float)
    if not p.any() or (p < 0.0).any() or len(p) > len(energies):
        raise ValueError(
            f"GATE exciton_weights: got: {len(p)} weights {p.tolist()} for {len(energies)} solved states; want: "
            "one per state from the lowest up, none negative, one positive; why: they are the probabilities of the "
            "excitons; fix: raise number_eigenvalues or shorten the list.")
    p, energies = p / p.sum(), np.asarray(energies, float)
    split = (np.diff(energies) < _ONE_LEVEL) & (np.abs(np.diff(np.pad(p, (0, len(energies) - len(p))))) > 1.0e-6)
    if split.any():
        log.warning(f"exciton_weights: states {(np.flatnonzero(split) + 1).tolist()} have the energy of the next one, "
                    "but another weight; only the slope of the whole level is defined: give its states one weight")
    psi_c, psi_v, w_r = data["psi_c_X"], data["psi_v_Y"], data["W_R"]
    n_s, n_mu, n_nu = psi_c.shape[2], psi_c.shape[3] // mesh.shape["x"], psi_v.shape[3] // mesh.shape["y"]
    room = _TILE_SHARE * float(device_budget_bytes()) / (16.0 * 5 * nk * n_s**2 * n_nu)
    direct, exchange = _direct_program(mesh, kgrid, max(1, min(n_mu, int(room)))), _exchange_program(mesh)
    spin = exchange_spin_weight(n_s, data["exchange_channel"]) / nk
    pairs = jnp.zeros((nk, psi_c.shape[3], psi_v.shape[3]), dtype=jnp.float64, device=NamedSharding(mesh, _PAIRS))
    n_v, n_c = int(data["n_val"]), int(data["n_cond"])
    rep = NamedSharding(mesh, P())
    dm_cc = jnp.zeros((nk, int(amplitudes.shape[2]), int(amplitudes.shape[2])), dtype=jnp.complex128, device=rep)
    dm_vv = jnp.zeros((nk, int(amplitudes.shape[3]), int(amplitudes.shape[3])), dtype=jnp.complex128, device=rep)
    dm_accum = _dm_accum_program(mesh)
    n_c_i, n_v_i = np.int32(n_c), np.int32(n_v)
    slopes, parts = [jnp.zeros_like(a) for a in (psi_c, psi_v)], np.zeros(2)
    for s in np.flatnonzero(p):
        x = amplitudes[s, 0]
        dm_cc, dm_vv = dm_accum(dm_cc, dm_vv, p[s], x, n_c_i, n_v_i)
        e_w, *of_w, pairs = direct(p[s], x, psi_c, psi_v, w_r, pairs)
        e_v, *of_v = exchange(p[s] * spin, x, psi_c, psi_v, data["psi_c_Y_cX"], data["psi_v_X_vY"], data["V_q0"])
        slopes = [a + b + c for a, b, c in zip(slopes, of_w, of_v)]
        parts += [float(gather_to_host(e)) for e in (e_v, e_w)]
    # Omega = sum P[m, n] h[n, m]: electrons, and holes with the other sign.
    dm_cc_h, dm_vv_h = (np.asarray(gather_to_host(a)) for a in (dm_cc, dm_vv))
    dm = np.zeros((nk, n_v + n_c, n_v + n_c), dtype=np.complex128)
    dm[:, n_v:, n_v:] = dm_cc_h[:, :n_c, :n_c]
    dm[:, :n_v, :n_v] = dm_vv_h[:, :n_v, :n_v]
    # JAX: dE = Re sum g d psi.
    half_c, half_v = (0.5 * jnp.conj(g) for g in slopes)
    on_c = _virial_program(mesh, "x")(psi_c, half_c)
    on_v = _virial_program(mesh, "y")(psi_v, half_v)
    slope_c, slope_v, on_c, on_v = (np.asarray(gather_to_host(a)) for a in (
        half_c, half_v, on_c, on_v))
    out = dict(
        density_matrix=dm, psi_c=slope_c[:, :n_c], psi_v=slope_v[:, :n_v], kgrid=kgrid, weights=p,
        pairs=pairs * (-1.0 / sqrt(nk)), exchange=float(parts[0]), direct=float(parts[1]),
        virial=np.concatenate([on_v[:, :n_v], on_c[:, :n_c]], axis=1),
        omega=float(p @ energies[:len(p)]))
    eps = np.concatenate([np.asarray(gather_to_host(e))[:, :n] for e, n in (
        (data["eps_v"], n_v), (head_shifted_eps_c(data["eps_c"], data), n_c))], axis=1)
    out["bands"] = float(np.einsum("knn,kn->", dm, eps).real)
    error = out["bands"] + out["exchange"] + out["direct"] - out["omega"]
    if not abs(error) < _ENERGY_ERROR:
        raise ValueError(
            f"GATE exciton_gradient_energy: got: {out['omega']:.8f} Ry from the solver and {error:+.1e} Ry more from "
            f"the function that is differentiated; want: {_ENERGY_ERROR:.0e}; why: the slopes would belong to another "
            "energy; fix: a tighter davidson_tol_mev, else a defect, please report it.")
    log.info(f"  exciton gradient: Omega {out['omega'] * RYD_TO_EV:.5f} eV = bands {out['bands'] * RYD_TO_EV:.5f} + "
             f"exchange {out['exchange'] * RYD_TO_EV:.5f} + direct {out['direct'] * RYD_TO_EV:.5f}")
    return out


@lru_cache(maxsize=2)
def _dm_accum_program(mesh):
    """Stream one exciton ``x (c, v, k)`` into device ``(dm_cc (k, c, c), dm_vv (k, v, v))``."""
    from lxkit import ordered_psum

    def local(dm_cc, dm_vv, weight, x, n_c, n_v):
        c_loc, v_loc = int(x.shape[0]), int(x.shape[1])
        c_live = (lax.axis_index("x") * c_loc + jnp.arange(c_loc, dtype=jnp.int32)) < n_c
        v_live = (lax.axis_index("y") * v_loc + jnp.arange(v_loc, dtype=jnp.int32)) < n_v
        x_live = jnp.where(c_live[:, None, None] & v_live[None, :, None], x, 0.0)
        by_c, by_v = _all(x_live, "x", 0), _all(x_live, "y", 1)
        d_cc = ordered_psum(weight * jnp.einsum("cvk,dvk->kcd", by_c, jnp.conj(by_c)), "y").astype(jnp.complex128)
        d_vv = ordered_psum(-weight * jnp.einsum("cvk,cuk->kvu", jnp.conj(by_v), by_v), "x").astype(jnp.complex128)
        return dm_cc + d_cc, dm_vv + d_vv

    return _compiled(mesh, local, (P(), P(), P(), _X, P(), P()), (P(), P()), donate_argnums=(0, 1))


@lru_cache(maxsize=2)
def _virial_program(mesh, axis: str):
    """``Re <psi_n|slope_n>`` ``(k, band)`` reduced deterministically along sharded axis ``axis``."""
    from lxkit import ordered_psum
    spec = P(None, None, None, axis)

    def local(psi, slope):
        return ordered_psum(jnp.sum(jnp.conj(psi) * slope, axis=(2, 3)).real, axis)

    return _compiled(mesh, local, (spec, spec), P())


def write_exciton_gradient(path: str, found: dict, data: dict, mesh, *, n_occ: int) -> str:
    """``exciton_gradient.h5``; the pair distribution, one matrix per lattice vector, is written by all ranks."""
    from common.collectives import collective_atomic_file_transaction
    from file_io.commit_state import assert_committed, open_h5_settled
    from file_io.slab_io import SlabIO
    from .bse_window import _generate_kpts_grid
    n_v, n_mu, dm = int(data["n_val"]), int(data["n_rmu"]), found["density_matrix"]
    first, shape = n_occ - n_v, (prod(found["kgrid"]), n_mu, n_mu)
    density = np.zeros((shape[0], first + dm.shape[1]))              # weights of the lowest bands
    density[:, first:] = np.einsum("knn->kn", dm).real
    small = dict(density=density, density_matrix=dm, virial=found["virial"], exciton_weights=found["weights"],
                 kpts=_generate_kpts_grid(*found["kgrid"], (0.0, 0.0, 0.0)),
                 psi_slope=np.concatenate([found["psi_v"], found["psi_c"]], axis=1)[..., :n_mu])
    numbers = {k: found[k] for k in ("omega", "bands", "exchange", "direct")} | dict(
        units="Ry", first_band=first, kgrid=np.asarray(found["kgrid"]))

    def write(staging):
        with SlabIO(staging, mode="w", mesh=mesh, expected_bytes=8 * prod(shape)) as io:
            io.create_dataset("pair_distribution", shape=shape, dtype=np.float64, attrs=numbers)
            io.write_slab("pair_distribution", found["pairs"], offset=(0, 0, 0))
            for name, value in small.items():
                io.write_attr(name, value)

    def validate(staging):
        with open_h5_settled(staging, "r") as f:
            assert_committed(f, path=staging)
    collective_atomic_file_transaction(path, stage="bse.exciton_gradient", write=write, validate_file=validate)
    return path


@dataclass(frozen=True)
class ExcitonGradient:
    """Contents of ``exciton_gradient.h5`` (energies in Ry, bands counting from ``first``)."""

    path: str
    first: int
    omega: float
    bands: float
    exchange: float
    direct: float
    kgrid: tuple[int, int, int]
    kpts: np.ndarray            # (n_k, 3) fractional
    density_matrix: np.ndarray  # (n_k, n, n)
    psi_slope: np.ndarray       # (n_k, n, nspinor, n_mu)
    virial: np.ndarray          # (n_k, n)

    @property
    def stop(self) -> int:
        return self.first + self.density_matrix.shape[1]


def read_exciton_gradient(path: str, *, k_crys=None, mesh=None) -> ExcitonGradient | None:
    """Read ``exciton_gradient.h5`` (or return None if ``path`` holds weights only).

    If ``k_crys`` is given, reorders the k axis of ``kpts``, ``density_matrix``, ``psi_slope``,
    and ``virial`` to match ``k_crys`` modulo reciprocal lattice vectors.
    """
    from file_io.commit_state import open_h5_settled, rank0_read_payload

    def _read():
        with open_h5_settled(path, "r") as f:
            if "pair_distribution" not in f:
                return None
            of = f["pair_distribution"].attrs
            return (
                {k: float(of[k]) for k in ("omega", "bands", "exchange", "direct")},
                int(of["first_band"]),
                tuple(int(n) for n in of["kgrid"]),
                *(np.asarray(f[k][()]) for k in ("kpts", "density_matrix", "psi_slope", "virial")),
            )

    found = (_read() if mesh is None
             else rank0_read_payload(path, stage="bse.exciton_gradient.read", read=_read, mesh=mesh))
    if found is None:
        return None
    numbers, first, kgrid, k, p, slope, virial = found
    if k_crys is not None:
        d = np.asarray(k_crys, float)[:, None] - np.asarray(k, float)[None]
        err = np.abs(d - np.rint(d)).max(axis=2)
        at = err.argmin(axis=1)
        max_err = float(err[np.arange(len(at)), at].max()) if len(at) else 0.0
        if max_err >= 1.0e-6 or len(np.unique(at)) != len(at):
            raise ValueError(
                f"GATE exciton_gradient_kpts: got k-point match error {max_err:.2e} with "
                f"{len(np.unique(at))}/{len(at)} unique matches for {path}; want exact bijection (< 1e-6); "
                "fix: match WFN k-grid to the BSE run that produced exciton_gradient.h5."
            )
        k, p, slope, virial = k[at], p[at], slope[at], virial[at]
    return ExcitonGradient(
        path=path, first=first, **numbers, kgrid=kgrid,
        kpts=k, density_matrix=p, psi_slope=slope, virial=virial,
    )


def read_pair_distribution(path: str, kgrid: tuple[int, int, int], basis, mesh, *, partition_spec):
    """Read distributed ``pair_distribution`` ``(N_R, n_can, n_can)`` from ``exciton_gradient.h5``."""
    from file_io.slab_io import SlabIO

    n_r, n = int(prod(kgrid)), int(basis.n_canonical)
    with SlabIO(path, mode="r", mesh=mesh) as io:
        return io.read_slab(
            "pair_distribution", shape=(n_r, n, n), dtype=np.float64,
            mesh=mesh, partition_spec=partition_spec,
            offset=(0, 0, 0), valid_shape=(n_r, int(basis.n_logical), int(basis.n_logical)),
        )
