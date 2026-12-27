"""Bands above ``number_bands`` in the screened interaction ("the tail").

chi0 is summed over the stored bands ``a <= P``.  The transitions into the other bands
start at the edge ``Delta = eps_P - eps_VBM`` (tens of eV), so they respond almost
statically.  They are added here without empty states, without a second ISDF fit and
without new poles in the W model.  Theory: docs/theory/band-tail.md.

1.  Closure moments ``M_kappa`` (kappa = 0..3) of ALL transitions between the Coulomb
    potentials of the interpolation vectors (:mod:`gw.band_tail_moments`), minus the
    stored bands (:func:`gw._bank_moments.stored_band_moments`).
2.  Four moments give the static response of the tail ``K_t(0)`` and its value on the
    imaginary axis (:mod:`solvers.moment_tail`).
3.  The static part goes into the Coulomb matrix the W model is built with,
    ``V~ = H [1 + K_t(0)]^-1 H`` with ``V = H H``.  Nothing else in that stage changes.
4.  What is left, ``W - V - (W_A - V~)``, decays on the scale of the edge.  One Dyson
    solve at each of two imaginary frequencies fixes it as three poles at universal
    energies with matrix residues.  They are Hermitian, not positive, and enter Sigma_c
    as a :class:`gw.mpa.sigma_pole_source.SharedPoleSource` in a second, short sweep.

Scope: one-shot scalar charge RPA with ``compute_mode = tangential``, time-reversal
symmetry, a nonmagnetic semilocal DFT start.  Everything else refuses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
from importlib.util import find_spec
import dataclasses
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import timing
from common.log import get_logger
from common.units import RYD_TO_EV
from solvers.moment_tail import (
    COMMON_NODES, COMMON_POLES, DenseOps, common_pole_residues, confine_zeroth,
    hermitian, shifted_sum)

from . import band_tail_moments as btm

log = get_logger(__name__)

_FACE = P(None, "x", "y")
_BY_MU = P(None, ("x", "y"), None)
#: Occupations below this do not define the edge (smearing tails).
_EDGE_OCCUPATION = 1.0e-3
#: Largest mean ``<H - eps>`` per occupied electron the rebuilt Hamiltonian may show.
_HAMILTONIAN_TOL_RY = 5.0e-3
#: Relative weight the per-atom bases of the nonlocal kernels may drop.
_KERNEL_TOL = 1.0e-3
#: The projectors are switched off smoothly between this fraction of the density cutoff
#: radius and the cutoff itself (a sharp end rings far outside the projector sphere), and
#: their spheres reach this many wavelengths of that cutoff beyond the pseudopotential's
#: radius.  Measured on Si at 25 Ry (3.0 bohr) against brute force on the same grid:
#: M_1, M_2, M_3 of all transitions to 5e-5, 2e-4, 1e-3 at finite q.
_PROJECTOR_TAPER = 0.7
_SPHERE_MARGIN = 5.0 / 3.0


def band_tail_enabled(config) -> bool:
    """Whether the deck asks for the tail (``w_band_tail = true``)."""
    return bool(getattr(getattr(config, "screening", None), "w_band_tail", False))


def validate_band_tail(config, meta, sym, mode, *, self_consistent: bool) -> None:
    """Refuse every route the closure is not derived for."""
    from .gw_config import ComputeMode, ScreeningDiagrams, uses_full_bispinor_tangential

    def refuse(got, want, why):
        raise ValueError(f"GATE w_band_tail_scope: got: {got}; want: {want}; why: {why}; "
                         "fix: set w_band_tail = false.")
    if mode is not ComputeMode.TANGENTIAL or uses_full_bispinor_tangential(config):
        refuse(f"compute_mode = {mode.value}", "the scalar charge tangential route",
               "the tail enters through that route's Coulomb matrix and pole sweep")
    if self_consistent:
        refuse("qp_solver = self_consistent", "a one-shot run",
               "the stored bands are subtracted as eigenstates of the DFT Hamiltonian")
    if config.screening.diagrams is not ScreeningDiagrams.W_RPA:
        refuse(f"screening_diagrams = {config.screening.diagrams.value}", "w_rpa",
               "the moments are those of the RPA bubble")
    if not bool(sym.trs_allowed):
        refuse("a crystal without time-reversal symmetry", "time reversal",
               "the closure tables average k and -k")
    if int(meta.nspinor) > 2 or int(getattr(meta, "nspin", 1)) != 1:
        refuse(f"nspinor = {meta.nspinor}, nspin = {getattr(meta, 'nspin', 1)}",
               "scalar or two-component orbitals, one spin channel",
               "the occupied tables are built for these")


@dataclass
class BandTail:
    """The tail of one run, between the screening stage and Sigma_c."""

    edge_ry: float
    v_screen: object                    # V~ in the container of V
    wedge: object                       # that container without values
    root: jax.Array                     # H = V^(1/2), (nq, mu, mu), packed
    root_inv: jax.Array
    weak: jax.Array                     # C = [1 + K_t(0)]^-1 in the frame of H
    kernel_change: tuple                # K_t(i nu_s) - K_t(0), s = 1, 2
    residues: jax.Array | None = None   # B_k (3, nq, mu, mu) Ry: W ~ 2 B g / (z^2 - g^2)
    receipt: dict = field(default_factory=dict)

    @property
    def poles_ry(self) -> np.ndarray:
        return self.edge_ry * np.asarray(COMMON_POLES)

    def release_work(self) -> None:
        self.root = self.root_inv = self.weak = None
        self.kernel_change = ()


# ---------------------------------------------------------------------------
# Dense algebra on the mesh
# ---------------------------------------------------------------------------

def face_ops(mesh_xy, n: int, *, local: bool) -> DenseOps:
    """:class:`solvers.moment_tail.DenseOps` on ``P(None, 'x', 'y')`` stacks.

    ``local`` runs whole matrices per rank (many small q), else the distributed
    providers; no operation replicates a matrix.
    """
    import distrib_la
    from common.collectives import transpose_xy
    route = "batch_reshard" if local else "auto"
    lu = distrib_la.plan("solve_lu", mesh_xy, n=int(n), batched_route=route,
                         backend="auto" if local else "distributed",
                         cpu_absent_fallback=not local)
    eig = distrib_la.plan("eigh", mesh_xy, n=int(n), batched_route=route)

    def shift(a, c):
        ones = jnp.full((a.shape[0], a.shape[-1]), float(c), dtype=jnp.float64)
        return a + distrib_la.diagonal_like(ones, a)
    return DenseOps(
        mm=partial(distrib_la.matmul, mesh=mesh_xy, batched_route=route),
        solve=lambda a, b: lu.batched(a, b),
        eigh=lambda a: eig.batched(a),
        dagger=lambda a: jnp.conj(transpose_xy(a, mesh_xy)),
        shift=shift)


# ---------------------------------------------------------------------------
# The crystal: occupied orbitals, potential, projectors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Occupied:
    """Occupied orbitals of the full k grid in G space, and the edge of the tail."""

    orbitals: list                      # (k_crys, g_int, coeff, f, eps) per k
    edge_ry: float
    top_ry: float                       # highest occupied level
    n_stored: int


def _occupied(wfns, wfn, meta) -> _Occupied:
    from ._bank_quadrature import response_weights
    energy, f, _, _, census = response_weights(wfns, meta)
    if int(census["band_start"]) != 0:
        raise ValueError(
            f"GATE w_band_tail_bands: got: first band {census['band_start']}; want: 0; why: "
            "every band left out below would be counted as part of the tail; fix: include all "
            "occupied bands of the WFN.")
    count = int(census["band_stop"])
    n_occ = int(np.flatnonzero((f > 1.0e-10).any(axis=0)).max()) + 1
    top = float(energy[f > _EDGE_OCCUPATION].max())
    edge = float(energy[:, count - 1].min()) - top
    if n_occ >= count or edge * RYD_TO_EV < 15.0:
        raise ValueError(
            f"GATE w_band_tail_edge: got: {count} stored bands reaching {edge * RYD_TO_EV:.1f} eV "
            "above the occupied states; want: at least 15 eV (about 40 eV for 1 % accuracy); "
            "why: the tail is treated as fast; fix: raise number_bands.")
    g_all = np.asarray(wfn.gvecs(k="full_bz"))
    ngk = np.asarray(wfn.ngk_valid(k="full_bz"))
    k_all = np.asarray(wfn.kvecs(k="full_bz"))
    orbitals = []
    for ik in range(int(k_all.shape[0])):
        c = np.asarray(wfn.load_process_local(bands=(0, n_occ), k=[ik]))[0]
        n = int(ngk[ik])
        orbitals.append((k_all[ik], g_all[ik, :n], c[..., :n], f[ik, :n_occ], energy[ik, :n_occ]))
    return _Occupied(orbitals, edge, top, count)


@dataclass(frozen=True)
class _Crystal:
    """Everything the closure moments need that does not depend on q."""

    grid: tuple
    cart: np.ndarray                    # crystal -> Cartesian momentum (1/bohr)
    theta: np.ndarray                   # orbital tables
    sphere: btm.SphereKernels | None


def _sphere_radii(wfn, pseudos, tau, avec) -> np.ndarray:
    """Radius (bohr) of each atom's projector sphere.

    The projectors end at the cutoff radius of the pseudopotential.  On the FFT grid
    they are band limited at the density cutoff ``2 sqrt(E_cut)``, which adds a few
    wavelengths of that cutoff.
    """
    from psp.species import extract_species
    reach = {int(sp.z_atomic): float(sp.r[(int(sp.kkbeta) or len(sp.r)) - 1])
             for sp in extract_species(pseudos)}
    d = np.asarray(tau)[:, None] - np.asarray(wfn.atom_crys, float)[None]
    d -= np.rint(d)
    kind = np.asarray(wfn.atom_types, int)[np.argmin((d**2).sum(-1), axis=1)]
    radii = (np.array([reach[int(z)] for z in kind])
             + _SPHERE_MARGIN * np.pi / np.sqrt(float(wfn.ecutwfc)))
    # A sphere must not meet its own periodic image.
    shifts = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    images = np.linalg.norm(shifts[np.any(shifts != 0, axis=1)] @ avec, axis=1)
    return np.minimum(radii, 0.5 * images.min() - 1.0e-6)


def _crystal(wfn, sym, meta, config, occ: _Occupied, *, mesh_xy, receipt) -> _Crystal:
    from common.fft_helpers import SphereBoxPlan
    from file_io.qe_save_reader import dft_sys_dim
    from psp.pseudos import load_pseudopotentials_agreed
    from psp.scf_potential import build_dft_potentials, build_rho_val_from_wfn
    from psp.vnl_ops import build_dense_E_super, build_vnl_kdata_from_kvec, build_vnl_setup
    from vcoul import CoulombGeometry

    if find_spec("jax_xc") is None:
        raise ValueError(
            "GATE w_band_tail_xc: got: no jax_xc package; want: the patched jax_xc 0.0.11; why: the "
            "moments need the Kohn-Sham potential of the WFN; fix: install it with "
            "config/<site>/install_deps.sh --with-xc, or set w_band_tail = false.")
    base = getattr(config, "input_dir", None) or "."
    pseudos, _ = load_pseudopotentials_agreed(
        getattr(config, "_pseudo_dir", None) or base, base, mesh=mesh_xy)
    rho = build_rho_val_from_wfn(wfn, sym, meta, int(wfn.nelec))
    v_scf, _, _ = build_dft_potentials(
        wfn, pseudos, rho,
        truncation_2d=int(dft_sys_dim(wfn, fallback=int(meta.sys_dim))) == 2)
    if v_scf.ndim != 3:
        raise ValueError(
            "GATE w_band_tail_magnetic: got: a spin-dependent Kohn-Sham potential; want: a scalar "
            "one; why: the tables assume a nonmagnetic start; fix: set w_band_tail = false.")
    grid = tuple(int(n) for n in v_scf.shape)
    n_r, n_k = int(np.prod(grid)), len(occ.orbitals)
    cart = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
    avec = 2.0 * np.pi * np.linalg.inv(cart).T
    laps = [time.monotonic()]
    theta = btm.orbital_tables(occ.orbitals, v_scf, cart=cart, n_k=n_k)
    jax.block_until_ready(theta)
    laps.append(time.monotonic())

    # Projectors on the FFT grid.  Their table must reach the density sphere, not the
    # wavefunction sphere: F psi has components beyond the latter.
    full = SphereBoxPlan.full(grid)
    e_max = 4.0 * float(wfn.ecutwfc)
    setup = build_vnl_setup(wfn, pseudos=pseudos, nspinor=int(wfn.nspinor),
                            q_max=1.02 * np.sqrt(e_max), derivatives=False)
    if int(setup.total_R) == 0:
        return _Crystal(grid, cart, theta, None)
    axes = [np.fft.fftfreq(n, 1.0 / n).astype(int) for n in grid]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    g = g[((g @ cart) ** 2).sum(1) <= e_max]
    z = build_vnl_kdata_from_kvec(np.zeros(3), g, setup).Z
    reach = np.sqrt(((g @ cart) ** 2).sum(1) / e_max)
    ramp = np.clip((reach - _PROJECTOR_TAPER) / max(1.0 - _PROJECTOR_TAPER, 1.0e-9), 0.0, 1.0)
    z = z * jnp.asarray(np.cos(0.5 * np.pi * ramp) ** 2)[None]
    coupling = np.asarray(build_dense_E_super(setup))
    owner = np.asarray(setup.row_atom_idx)
    v0 = v_scf - occ.top_ry
    tau_all = np.asarray(setup.atom_tau)
    radii = _sphere_radii(wfn, pseudos, tau_all, avec)
    atoms = []
    for a in range(int(tau_all.shape[0])):
        rows = np.flatnonzero(owner == a)
        beta = full.compact_to_rbox(
            full.scatter_gvecs(z[rows], g[:, 0], g[:, 1], g[:, 2]), norm="forward")
        e = coupling[:, :, rows][:, :, :, rows]
        index, position = btm.sphere_points(tau_all[a], radii[a], grid, avec)
        b, c = btm.nonlocal_powers(beta, e, v0, cart=cart, index=index)
        atoms.append((index, position, b, c))
    laps.append(time.monotonic())
    on_atoms = []
    for k, g_int, coeff, f, eps in occ.orbitals:
        u = full.compact_to_rbox(full.scatter_gvecs(
            jnp.asarray(coeff), g_int[:, 0], g_int[:, 1], g_int[:, 2]), norm="forward")
        u = u.reshape(*u.shape[:2], n_r)
        on_atoms.append((k, [np.asarray(u[:, :, jnp.asarray(at[0])]) for at in atoms], f, eps))
    sphere = btm.sphere_kernels(on_atoms, atoms, n_k=n_k, n_r=n_r, e_ref=occ.top_ry,
                                tol=_KERNEL_TOL)

    # <psi | H - eps | psi> = 0 state by state; its sum must vanish.  This catches a
    # potential that is not the one the orbitals belong to.
    local = float(np.asarray(jnp.mean(theta[0, 1])))
    on_b = np.sum(sphere.basis, axis=1)                                 # F = 1 on every sphere
    nonlocal_ = float(np.einsum("ar,ars,as->", on_b, sphere.kernel[0], on_b))
    electrons = float(sum(np.sum(o[3]) for o in occ.orbitals)) / n_k
    residual = (local + nonlocal_) / max(electrons, 1.0e-12)
    laps.append(time.monotonic())
    receipt["seconds"].update(zip(("  tables", "  projectors", "  atom kernels"), np.diff(laps)))
    receipt.update(sphere_points=int(sphere.index.shape[1]), sphere_rank=int(sphere.basis.shape[2]),
                   sphere_radius_bohr=float(max(radii)), hamiltonian_residual_ry=residual,
                   nonlocal_energy_ry=nonlocal_ / max(electrons, 1.0e-12))
    if abs(residual) > _HAMILTONIAN_TOL_RY:
        raise ValueError(
            f"GATE w_band_tail_hamiltonian: got: mean <H - eps> = {residual:.2e} Ry per occupied "
            f"band; want: below {_HAMILTONIAN_TOL_RY:g}; why: the rebuilt DFT Hamiltonian is not the one of the WFN "
            "(functional, pseudopotential, +U or hybrid exchange); fix: w_band_tail = false.")
    return _Crystal(grid, cart, theta, sphere)


# ---------------------------------------------------------------------------
# Closure moments between the potentials of the interpolation vectors
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _rows_program(mesh_xy, grid, plan, block: int, with_sphere: bool):
    """Each rank filters and transforms its own interpolation vectors."""
    def local(z, v, g, mask, q, theta, sphere, cart):
        f = z[0] * v[None, :]
        n, n_g = f.shape
        n_b = -(-n // block)
        f = jnp.pad(f, ((0, n_b * block - n), (0, 0))).reshape(n_b, block, n_g)
        left, right = jax.lax.map(
            lambda x: btm.closure_rows(x, g, q, theta=theta, grid=grid, cart=cart, plan=plan,
                                       sphere=sphere if with_sphere else None, mask=mask), f)
        n_x = left.shape[-1]
        right = jnp.moveaxis(right, 1, 0).reshape(btm.N_MOMENTS, 1, n_b * block, n_x)
        return left.reshape(1, n_b * block, n_x)[:, :n], right[:, :, :n]
    rep = P()
    body = jax.shard_map(
        local, mesh=mesh_xy,
        in_specs=(_BY_MU, rep, rep, rep, rep, rep, rep, rep),
        out_specs=(_BY_MU, P(None, None, ("x", "y"), None)), check_vma=False)
    return jax.jit(body)


def _contract(left, right, mesh_xy):
    """``sum_x conj(left[mu, x]) right[nu, x]`` as a ``(1, mu, mu)`` face."""
    from common.collectives import device_put_process_local_cached
    from .v_q_g_flat import _make_q_tile_kernel, _plan_vq_tiles
    n_mu, n_x = int(left.shape[1]), int(left.shape[2])
    _, panel, _ = _plan_vq_tiles(
        n_q=1, n_rmu_L=n_mu, n_rmu_R=n_mu, ngkmax=n_x, same_zeta=False, n_sub=0,
        mesh_xy=mesh_xy, g_chunk=None, budget_bytes=None)
    kernel = _make_q_tile_kernel(mesh_xy, n_mu, n_mu, n_x, panel, 1,
                                 write_g0=False, same_zeta=False)
    carry = jnp.zeros((1, n_mu, n_mu), jnp.complex128, device=NamedSharding(mesh_xy, _FACE))
    unused = jnp.zeros((1, n_mu), jnp.complex128, device=NamedSharding(mesh_xy, P(None, "x")))
    ones = device_put_process_local_cached(
        np.ones((1, n_x), dtype=np.complex128), NamedSharding(mesh_xy, P(None, None)))
    out, _ = kernel(carry, unused, left, right, ones, jnp.int32(0))
    return out


def _zeta_reader(zeta_source, meta, mesh_xy):
    """``read(iq) -> zeta (1, mu_packed, n_G)`` at ``P(None, ('x','y'), None)``, and its G lists."""
    if hasattr(zeta_source, "materialize_1q_zeta"):
        return (zeta_source.materialize_1q_zeta, np.asarray(zeta_source.gvec_components),
                np.asarray(zeta_source.ngk_per_q), lambda: None)
    from file_io.isdf_header import off_box_lattice
    from file_io.restart_bundle import open_zeta
    loader = open_zeta(str(zeta_source), mesh=mesh_xy,
                       centroid_lattice=off_box_lattice(meta.mu_basis.lattice, meta.fft_grid))
    loader.__enter__()

    def read(iq):
        z = loader.read_zeta_G_slab(q_offset=int(iq), q_count=1, mu_offset=0,
                                    mu_count=int(meta.mu_basis.n_canonical))
        return meta.mu_basis.pack_axis(z, 1, spec=_BY_MU, consume=True)
    return (read, np.asarray(loader.gvec_components), np.asarray(loader.ngk_per_q),
            lambda: loader.__exit__(None, None, None))


def closure_matrices(crystal: _Crystal, op, wfn, meta, config, *, zeta_source, mesh_xy):
    """The four closure moments between ``v zeta_mu``: ``(nq, mu, mu)`` faces, Ry units."""
    from common.collectives import device_put_process_local, device_put_process_local_cached
    from common.fft_helpers import SphereBoxPlan
    from vcoul import CoulombGeometry
    from .compute_vcoul import compute_v_q_per_G
    from .v_q_g_flat import v_head_fn_in_V

    read, g_all, ngk, close = _zeta_reader(zeta_source, meta, mesh_xy)
    try:
        n_q = int(op.values.shape[0])
        if int(g_all.shape[0]) != n_q:
            raise ValueError(
                f"GATE w_band_tail_zeta_rows: got: {g_all.shape[0]} zeta rows for {n_q} rows of V; "
                "want: one per q; why: fields and Coulomb matrix must share q; fix: rebuild zeta.")
        q_frac = _wedge_q(op, meta)
        geometry = CoulombGeometry.from_wfn(wfn)
        bare = config.head.bare_coulomb_cutoff
        v = np.asarray(compute_v_q_per_G(
            q_frac, g_all, bvec=geometry.bvec, cell_volume=float(meta.cell_volume),
            sys_dim=int(meta.sys_dim),
            vcoul_cutoff_ry=float(wfn.ecutwfc if bare is None else bare),
            bdot=np.asarray(wfn.bdot, float) if int(meta.sys_dim) == 0 else None,
            fft_grid=np.asarray(meta.fft_grid, np.int32),
            v_head_fn=v_head_fn_in_V(
                mc_average_vcoul_body=bool(getattr(config.head, "mc_average_vcoul_body", False)),
                sys_dim=int(meta.sys_dim), kgrid=tuple(int(n) for n in meta.kgrid),
                bvec=geometry.bvec, cell_volume=float(meta.cell_volume))), dtype=np.float64)
        n_g = int(g_all.shape[-1])
        live = np.arange(n_g)[None] < ngk[:, None]
        g_live = np.where(live[:, None, :], g_all, 0)
        plan = SphereBoxPlan.from_gvecs(g_live[:, 0], g_live[:, 1], g_live[:, 2],
                                        crystal.grid, mask=live)
        rep = NamedSharding(mesh_xy, P())
        put = partial(device_put_process_local_cached, sharding=rep)
        theta = device_put_process_local(np.asarray(crystal.theta), rep)
        s = crystal.sphere
        sphere = () if s is None else tuple(put(np.asarray(x)) for x in (
            s.index, s.position, s.basis, s.kernel))
        # 27 complex fields per interpolation vector in flight; about 1 GiB of them.
        block = int(np.clip(2**30 // (27 * 16 * int(np.prod(crystal.grid))), 1, 32))
        rows = _rows_program(mesh_xy, crystal.grid, plan, block, s is not None)
        out = [[] for _ in range(btm.N_MOMENTS)]
        for iq in range(n_q):
            zeta = read(iq)
            left, right = rows(zeta, put(v[iq]), put(g_live[iq].T.astype(np.int32)), put(live[iq]),
                               put(q_frac[iq]), theta, sphere, put(crystal.cart))
            for kappa in range(btm.N_MOMENTS):
                out[kappa].append(_contract(left, right[kappa], mesh_xy))
            del zeta, left, right
        return [_stack_q(parts, mesh_xy) for parts in out]
    finally:
        close()


def _wedge_q(op, meta) -> np.ndarray:
    """Crystal q of V's rows, in the convention of the zeta sphere."""
    if op.is_whole_zone():
        kg = np.asarray(meta.kgrid, int)
        q = np.stack(np.unravel_index(np.arange(int(op.values.shape[0])), kg), -1) / kg
        return np.where(q > 0.5 + 1e-9, q - 1.0, q)
    return np.asarray(op.q_irr_frac, dtype=np.float64)


@lru_cache(maxsize=8)
def _concat_program(sharding):
    return jax.jit(lambda parts: jnp.concatenate(parts, axis=0), out_shardings=sharding)


def _stack_q(parts, mesh_xy):
    return parts[0] if len(parts) == 1 else _concat_program(NamedSharding(mesh_xy, _FACE))(parts)


# ---------------------------------------------------------------------------
# The two stages around the W model
# ---------------------------------------------------------------------------

def _project_symmetry(x, op, meta, sym):
    """Real (time-reversal even) matrices at q = -q, as V itself is stored."""
    from .v_q_g_flat import q_wedge
    if op.is_whole_zone():
        return x
    _, policy = q_wedge(sym=sym, centroid_indices=meta.mu_basis.canonical_indices, meta=meta,
                        context="band_tail")
    out, _ = policy.project_fixed_q(x, np.asarray(op.full_rows), measure=False)
    return out


def tail_kernels(ops: DenseOps, moments, g_s: float, edge: float):
    """``C = [1 + K_t(0)]^-1`` and ``K_t(i nu_s) - K_t(0)`` from scaled tail moments.

    ``moments[kappa]`` is ``M_kappa / edge**kappa`` between Coulomb-orthonormal fields;
    ``K_t(z) = 2 g_s int dmu x / (x^2 - z^2)``.
    """
    a0 = shifted_sum(ops, moments, 0.0)
    k0 = (2.0 * g_s / edge) * a0
    one = ops.shift(0.0 * k0, 1.0)
    weak = hermitian(ops, ops.solve(k0 + one, one))
    change = []
    for nu in COMMON_NODES[1:]:
        a = shifted_sum(ops, moments, 1j * nu)
        change.append((g_s / edge) * (a + ops.dagger(a)) - k0)
    return weak, tuple(change)


def common_pole_samples(ops: DenseOps, weak, kernel_change, stored):
    """``T(i nu_s) = (V - V~) - (W - W_A)(i nu_s)`` at the common sample points, frame of H.

    ``stored[s-1]`` is ``C - W_A(i nu_s)``, the pole sum of the W model at ``nu_s``,
    s = 1, 2.  One general solve per point: ``W = (1 + W_A dK)^-1 W_A`` with
    ``dK = K_t(i nu) - K_t(0)``.
    """
    one = ops.shift(0.0 * weak, 1.0)
    samples = [one - weak]
    for change, s_a in zip(kernel_change, stored):
        w_a = weak - s_a
        w = ops.solve(ops.mm(w_a, change) + one, w_a)
        samples.append(hermitian(ops, one - weak - (w - w_a)))
    return samples


def build_band_tail(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy) -> BandTail:
    """Stage 1, before the W model: moments, static response, ``V~``."""
    from symmetry_maps import QirrOperator
    from ._bank_moments import stored_band_moments
    from .response_bank import _bank_execution, dense_layout
    from .tangential_screening import _coulomb_resource
    from .w_dyson import response_coulomb_powers

    if zeta_source is None:
        raise ValueError(
            "GATE w_band_tail_zeta: got: no interpolation vectors in G space; want: the live zeta or "
            "zeta_q.h5; why: the moments are integrals over their potentials; fix: do not restart "
            "without the zeta file, or set write_zeta_file = true.")
    started = time.monotonic()
    receipt: dict = dict(seconds={})
    walls = receipt["seconds"]

    def lap(name, since):
        walls[name] = time.monotonic() - since
        return time.monotonic()
    op = QirrOperator.of(V_q)
    qids = np.asarray(sym.q_irr_full_idx, np.int64)
    if int(op.values.shape[0]) != qids.size:
        raise ValueError(
            f"GATE w_band_tail_wedge: got: V on {op.values.shape[0]} q rows, screening on {qids.size}; "
            "want: the same irreducible rows; why: the tail is built once per row of V; fix: use an "
            "orbit-closed centroid set.")
    with timing.section("band_tail.occupied", announce=True, label="band tail: occupied tables"):
        occ = _occupied(wfns, wfn, meta)
        crystal = _crystal(wfn, sym, meta, config, occ, mesh_xy=mesh_xy, receipt=receipt)
        t = lap("occupied tables", started)
    with timing.section("band_tail.closure", announce=True, label="band tail: closure moments"):
        full = closure_matrices(crystal, op, wfn, meta, config, zeta_source=zeta_source,
                                mesh_xy=mesh_xy)
        jax.block_until_ready(full)
        t = lap("closure moments", t)
    meta.tangential_capacity.live_stages = ()
    bank_receipt = dict(seconds={}, memory=[], compiled=[])
    with timing.section("band_tail.stored", announce=True, label="band tail: stored bands"):
        stored = stored_band_moments(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(int(q) for q in qids),
            execute=_bank_execution(meta, mesh_xy, bank_receipt, config))
        jax.block_until_ready(stored)
        t = lap("stored bands", t)
    with timing.section("band_tail.algebra", announce=True, label="band tail: static response"):
        bank = dict(coulomb=_coulomb_resource(V_q, meta, sym, mesh_xy),
                    identity=dict(purpose="band_tail"))
        root, root_inv, _ = response_coulomb_powers(
            meta, config, mesh_xy=mesh_xy, bank_io=bank, q_span=(0, int(qids.size)))
        n = int(meta.mu_basis.n_packed)
        ops = face_ops(mesh_xy, n, local=dense_layout(meta, config, mesh_xy, n) == "local")
        edge = occ.edge_ry
        moments = []
        for kappa in range(btm.N_MOMENTS):
            m = ops.mm(ops.mm(root_inv, full[kappa]), root_inv)
            m = m - ops.mm(ops.mm(root, stored[kappa]), root)
            moments.append(hermitian(ops, m) / edge**kappa)
        del full, stored
        moments[0], moved = confine_zeroth(ops, moments)
        g_s = 2.0 / max(1, int(meta.nspinor_wfnfile))
        weak, change = tail_kernels(ops, moments, g_s, edge)
        v_screen = _project_symmetry(
            hermitian(ops, ops.mm(ops.mm(root, weak), root)), op, meta, sym)
        jax.block_until_ready(v_screen)
        receipt["moved_directions"] = [np.asarray(x).tolist() for x in moved]
        receipt["weakest"] = float(jnp.min(_diagonal(weak, mesh_xy)))
        lap("static response", t)
    receipt.update(edge_ev=edge * RYD_TO_EV, n_stored=occ.n_stored, n_mu=n, n_q=int(qids.size))
    walls["total before W"] = time.monotonic() - started
    tail = BandTail(
        edge_ry=edge, v_screen=op.with_values(v_screen), wedge=op, root=root,
        root_inv=root_inv, weak=weak, kernel_change=change, receipt=receipt)
    log.info(
        f"  W above band {occ.n_stored}: edge {edge * RYD_TO_EV:.1f} eV; Coulomb matrix weakened to "
        f">= {receipt['weakest']:.3f}; {int(np.sum(receipt['moved_directions']))} of "
        f"{n * int(qids.size)} directions confined; {walls['total before W']:.1f} s")
    return tail


@lru_cache(maxsize=4)
def _diagonal_program(mesh_xy):
    from .ppm_sigma import band_diagonal_slots
    slots = band_diagonal_slots(mesh_xy, 3)
    return jax.jit(lambda a: jnp.sum(jnp.real(slots(a)), axis=-1),
                   out_shardings=NamedSharding(mesh_xy, P()))


def _diagonal(a, mesh_xy):
    return _diagonal_program(mesh_xy)(a)


def finish_band_tail(tail: BandTail, handle, meta, config, *, sym, mesh_xy) -> None:
    """Stage 2, after the W model: two Dyson solves fix the residues of the common poles."""
    from file_io.tangential_store import (
        open_tangential_model, read_tangential_matrix, validate_tangential_model)
    from .response_bank import dense_layout
    started = time.monotonic()
    with timing.section("band_tail.common_poles", announce=True, label="band tail: common poles"):
        header = validate_tangential_model(
            handle["path"], expected_identity=handle["identity"], mesh_xy=mesh_xy,
            capacity=meta.tangential_capacity)
        n_q, n = int(tail.root.shape[0]), int(tail.root.shape[1])
        with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
            b, poles2, _ = read_tangential_matrix(io, (0, n_q), meta=meta, header=header)
        ops = face_ops(mesh_xy, n, local=dense_layout(meta, config, mesh_xy, n) == "local")
        hb = ops.mm(tail.root_inv, b)
        # The poles just built give W_A on the imaginary axis.
        stored = [ops.mm(hb * (1.0 / (poles2 + (nu * tail.edge_ry) ** 2))[:, None, :],
                         ops.dagger(hb)) for nu in COMMON_NODES[1:]]
        samples = common_pole_samples(ops, tail.weak, tail.kernel_change, stored)
        residues = []
        for d, g in zip(common_pole_residues(samples), tail.poles_ry):
            r = hermitian(ops, ops.mm(ops.mm(tail.root, d), tail.root)) * (0.5 * g)
            residues.append(_project_symmetry(r, tail.wedge, meta, sym))
        spec = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        tail.residues = _stack_program(spec)(residues)
        jax.block_until_ready(tail.residues)
        tail.release_work()
    tail.receipt["seconds"]["common poles"] = time.monotonic() - started


@lru_cache(maxsize=4)
def _stack_program(sharding):
    return jax.jit(lambda parts: jnp.stack(parts), out_shardings=sharding)


def add_band_tail_sigma(body, tail: BandTail, wfns, meta, mesh_xy, *, config, options: dict):
    """``Sigma_c`` of the common poles, evaluated and laid out exactly like ``body``."""
    from .mpa.sigma import compute_sigma_c_mpa_omega_grid
    from .mpa.sigma_pole_source import SharedPoleSource
    if tail.residues is None:
        raise ValueError("band tail: finish_band_tail was not run before Sigma_c")
    started = time.monotonic()
    diagrams = config.screening.diagrams
    basis = meta.mu_basis
    source = SharedPoleSource(
        tail.poles_ry, tail.residues, n_mu_logical=int(meta.n_rmu), mesh_xy=mesh_xy,
        provenance=dict(pole_model="band_tail_common_poles",
                        screening_diagrams=str(getattr(diagrams, "value", diagrams))),
        q_wedge=None if tail.wedge.is_whole_zone() else tail.wedge,
        already_packed=True, active_mask=basis.active_mask)
    with timing.section("band_tail.sigma", announce=True, label="band tail: Sigma_c"):
        extra = compute_sigma_c_mpa_omega_grid(
            wfns, source, meta, mesh_xy, sigma_w_model="mpa", odd_reference=False,
            **dict(options, fixed_quadrature_session=None))
        total = body.sigma_c_kij + extra.sigma_c_kij
        jax.block_until_ready(jax.tree.leaves(
            getattr(total, "matrices", None) or getattr(total, "pair", total)))
    tail.receipt["seconds"]["Sigma_c"] = time.monotonic() - started
    r = tail.receipt
    log.info("  band tail: " + ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                                         for k, v in r.items() if k != "seconds"))
    log.info("  band tail seconds: " + ", ".join(
        f"{k.strip()} {v:.1f}" for k, v in r["seconds"].items()))
    return dataclasses.replace(body, sigma_c_kij=total)
