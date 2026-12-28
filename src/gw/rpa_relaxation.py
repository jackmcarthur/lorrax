"""Response of the occupied orbitals and of the self-consistent potential, for all atoms at once.

An energy that is not stationary in the Kohn-Sham orbitals changes with the geometry by

    dE = sum_n 2 Re <psi_n|dH|chi_n>  +  sum_r w(r) dV(r)  +  sum_i 2 Re <dpsi_i|R_i> ,

``dH`` and ``dV`` the changes of the whole Kohn-Sham Hamiltonian and of its local part.  They hold the
ionic part and the Hartree and xc feedback of ``dpsi_i``.  One linear problem replaces the
``dpsi_i`` of every displacement by one set of orbitals ``z_i`` in the empty space,

    (H - E_i) z_i + P_e K[n_z] psi_i = -P_e (R_i + K[n_e] psi_i) ,

with ``K`` the Hartree and xc kernel, ``n_z = 2 Re sum psi_i^* z_i`` and ``n_e`` the density that
``chi`` and ``w`` form.  Then ``dE = sum_n 2 Re <psi_n|dV_ion|chi_n + z_n> + sum_r w dV_ion``: the
ionic potential is differentiated once, for all atoms.

The operator is symmetric, and positive if the DFT ground state is stable, so conjugate gradients
serve.  Insulators only: every state is full or empty.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P

from common import collectives

from . import band_tail_moments as btm
from .band_tail_crystal import here
from .rpa_rows import (
    _BY_ROW, _REP, _compiled, _everywhere, _transforms, combine, overlaps)


class Kernel(NamedTuple):
    """What the linear Hartree and xc potential needs, all on the FFT grid of the density."""

    density: jax.Array                  # valence and core, e / bohr^3
    core: jax.Array                     # the core alone, and its exact Fourier coefficients
    core_g: jax.Array
    g_cart: jax.Array                   # (nx, ny, nz, 3)
    bdot: jax.Array
    bvec: jax.Array


def make_kernel(crystal, wfn, mesh_xy) -> Kernel:
    from psp.dft_operators import build_G_cart
    from psp.ionic_gspace import build_ionic_and_core
    rho, pseudos, slab = crystal.mean_field
    _, core, core_g = build_ionic_and_core(wfn, pseudos, crystal.grid, truncation_2d=slab)
    g_cart = build_G_cart(*crystal.grid, float(wfn.blat) * np.asarray(wfn.bvec, float))
    return Kernel(*(_everywhere(np.asarray(a), mesh_xy) for a in (
        jnp.asarray(rho) + core, core, core_g, g_cart, np.asarray(wfn.bdot, float),
        np.asarray(wfn.bvec, float))))


def xc_potential(rho, kernel: Kernel):
    """The xc potential (Ry) of a density of valence and core."""
    from common.fft_helpers import SphereBoxPlan
    from psp.xc import compute_V_xc, pbe_functional
    box, (functional, level) = SphereBoxPlan.full(rho.shape), pbe_functional()
    core = jnp.real(box.compact_to_rbox(kernel.core_g))
    return compute_V_xc(rho, box.rbox_to_compact(rho - core + 0j) + kernel.core_g, kernel.g_cart,
                        functional, level)


def linear_potential(change, kernel: Kernel, *, blat: float, slab: bool, only: str = ""):
    """The first-order Hartree and xc potential (Ry) of a change of the density; ``only`` one of
    ``"hartree"`` and ``"xc"`` leaves out the other.

    Symmetric: ``sum_r a K[b] = sum_r b K[a]``.
    """
    from common.fft_helpers import SphereBoxPlan
    from psp.dft_operators import poisson_potential_from_rhoG

    def hartree():
        return jnp.real(poisson_potential_from_rhoG(
            SphereBoxPlan.full(change.shape).rbox_to_compact(change + 0j, norm="ortho"),
            kernel.bdot, kernel.bvec, blat, truncation_2d=slab))
    if only == "hartree":
        return hartree()
    _, xc = jax.jvp(lambda rho: xc_potential(rho, kernel), (kernel.density,), (change,))
    return xc if only == "xc" else xc + hartree()


# ---------------------------------------------------------------------------
# Programs on the rows of the orbitals
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _grid_program(mesh, grid):
    """Periodic parts of orbitals on the grid, ``(k, n, n_r)``."""
    to_grid, _ = _transforms(grid)
    return _compiled(mesh, lambda rows, index: lax.map(lambda x: to_grid(*x), (rows, index)),
                     (_BY_ROW, _REP), _BY_ROW)


@lru_cache(maxsize=4)
def _local_program(mesh, grid):
    """``v psi`` for one function ``v (n_r,)`` of the grid."""
    _, to_sphere = _transforms(grid)
    return _compiled(mesh, lambda psi, v, index: lax.map(
        lambda x: to_sphere(v * x[0], x[1]), (psi, index)), (_BY_ROW, _REP, _REP), _BY_ROW)


@lru_cache(maxsize=4)
def _source_program(mesh, grid, blat: float, slab: bool):
    """``scale (K[density] + v_H[charge]) psi``."""
    _, to_sphere = _transforms(grid)

    def local(psi, density, charge, index, kernel, scale):
        v = linear_potential(density, kernel, blat=blat, slab=slab)
        v = scale * (v + linear_potential(charge, kernel, blat=blat, slab=slab, only="hartree"))
        v = v.reshape(-1)
        return lax.map(lambda x: to_sphere(v * x[0], x[1]), (psi, index))
    return _compiled(mesh, local, (_BY_ROW, *([_REP] * 5)), _BY_ROW)


@lru_cache(maxsize=4)
def _hessian_program(mesh, grid, blat: float, slab: bool):
    """``(H - E) x + scale K[n_x] psi``, and ``n_x``; not projected."""
    from lxkit import ordered_psum
    to_grid, to_sphere = _transforms(grid)
    n_r = int(np.prod(grid))

    def local(x, psi, index, kinetic, k_crys, energy, live, ham, kernel, scale):
        n = x.shape[1]
        own = lax.axis_index(("x", "y")) * n + jnp.arange(n)

        def one(args):
            c, u0, ix, t, k, e = args
            u = to_grid(c, ix)
            v = ham.v_loc.reshape(-1) * u
            if ham.projectors is not None:
                v = v + btm.nonlocal_action(u[:, None], k, ham.projectors)[:, 0]
            return ((t[None] - e[:, None]) * c + to_sphere(v, ix),
                    jnp.sum(u0.real * u.real + u0.imag * u.imag, axis=0))
        h, n_x = lax.map(one, (x, psi, index, kinetic, k_crys, energy[:, own]))
        density = (2.0 / n_r) * ordered_psum(jnp.sum(n_x, axis=0), ("x", "y")).reshape(grid)
        v = scale * linear_potential(density, kernel, blat=blat, slab=slab).reshape(-1)
        out = h + lax.map(lambda a: to_sphere(v * a[0], a[1]), (psi, index))
        return out * live[own][None, :, None], density
    return _compiled(mesh, local, (_BY_ROW, _BY_ROW, *([_REP] * 8)), (_BY_ROW, _REP))


@lru_cache(maxsize=2)
def _dot_program(mesh):
    from lxkit import ordered_psum

    def local(a, b):
        return ordered_psum(jnp.sum(a.real * b.real + a.imag * b.imag), ("x", "y"))
    return _compiled(mesh, local, (_BY_ROW, _BY_ROW), _REP)


@lru_cache(maxsize=4)
def _pair_program(mesh, grid):
    """Local density and projector gradient of ``sum_n 2 Re <left_n| . |right_n>``."""
    from lxkit import ordered_psum
    to_grid, _ = _transforms(grid)
    n_r = int(np.prod(grid))

    def local(left, right, index, k_crys, projectors, moved):
        def one(carry, args):
            a, b, ix, k = args
            ua, ub = to_grid(a, ix), to_grid(b, ix)
            density = carry[0] + jnp.sum(ua.real * ub.real + ua.imag * ub.imag, axis=0)
            if projectors is None:
                return (density, carry[1]), None
            at, position, beta, coupling, _ = projectors
            phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", position, k))

            def on(u):
                s = u[..., at] * phase / n_r
                return (jnp.einsum("axs,nas->nax", beta, s),
                        jnp.einsum("adxs,nas->nadx", moved, s))
            (pa, da), (pb, db) = on(ua), on(ub)
            e = coupling[:, 0, 0]
            grad = (jnp.einsum("nadx,axy,nay->ad", jnp.conj(da), e, pb)
                    + jnp.einsum("nax,axy,nady->ad", jnp.conj(pa), e, db))
            return (density, carry[1] + 2.0 * jnp.real(grad)), None
        n_at = 0 if projectors is None else projectors.beta.shape[0]
        (density, grad), _ = lax.scan(one, (jnp.zeros(n_r), jnp.zeros((n_at, 3))),
                                      (left, right, index, k_crys))
        return (2.0 / n_r) * ordered_psum(density, ("x", "y")), ordered_psum(grad, ("x", "y"))
    return _compiled(mesh, local, (_BY_ROW, _BY_ROW, *([_REP] * 4)), (_REP, _REP))


@jax.jit
def _moved_projectors(z, cells, momentum, index, grid_like):
    """``d beta(r) / dR`` ``(3, n_beta, n_s)`` at the points ``index`` of one atom."""
    to_grid, _ = _transforms(grid_like.shape)
    return jnp.stack([jnp.real(to_grid(-1j * momentum[:, a] * z, cells))[:, index]
                      for a in range(3)])


def moved_projectors(crystal, mesh_xy):
    """The same for all atoms, ``(n_at, 3, n_beta, n_s)``, zero on the padding."""
    share, rows, own = crystal.projector_source
    grid = crystal.grid
    cells = jnp.asarray(np.ravel_multi_index(tuple((rows.g % np.asarray(grid)).T), grid), jnp.int32)
    momentum = jnp.asarray(rows.g @ np.asarray(crystal.hamiltonian.cart))
    out = []
    for a, index, _, b, _ in own:
        z, _ = rows.atom(a)
        live = np.any(np.asarray(b) != 0.0, axis=0)
        out.append(np.asarray(_moved_projectors(z, cells, momentum, jnp.asarray(index),
                                                jnp.zeros(grid))) * live)
    return _everywhere(share.gather(out), mesh_xy)


# ---------------------------------------------------------------------------
# The response
# ---------------------------------------------------------------------------

class Relaxation:
    """The linear problem of one ground state."""

    def __init__(self, crystal, states, wfn, mesh_xy):
        occupied, spheres, h = states.occupied, states.spheres, states.hamiltonian
        self.mesh, self.crystal, self.occupied, self.wfn = mesh_xy, crystal, occupied, wfn
        self.grid = crystal.grid
        self.blat, self.slab = float(wfn.blat), bool(crystal.mean_field[2])
        put = self.put = lambda a: _everywhere(np.asarray(a), mesh_xy)
        self.index, self.k_crys, self.kinetic, self.ham = h.index, h.k_crys, h.kinetic, h.ham
        self.energy, self.live = put(occupied.energy), put(occupied.live * 1.0)
        # Close to the inverse for short waves, and never large.
        self.inverse = put(np.where(spheres.live, 1.0 / (h.kinetic_host + 1.0), 0.0)[:, None])
        self.kernel = make_kernel(crystal, wfn, mesh_xy)
        self.psi = _grid_program(mesh_xy, self.grid)(occupied.rows, self.index)
        n_r = int(np.prod(self.grid))
        spin = 2.0 / max(1, int(wfn.nspinor))
        self.scale = put(np.float64(spin * n_r / (len(spheres.k_crys) * float(wfn.cell_volume))))

    def empty(self, x):
        """The part outside the occupied states."""
        inside = overlaps(x, self.occupied.rows, self.mesh)
        return x - combine(inside, self.occupied.rows, self.mesh, conj=True)

    def dot(self, a, b) -> float:
        return float(here(_dot_program(self.mesh)(a, b)))

    def xc(self) -> np.ndarray:
        """The xc potential of the ground state on the grid, Ry."""
        kernel = jax.tree.map(here, self.kernel)
        return np.asarray(jax.jit(xc_potential)(kernel.density, kernel))

    def local(self, v, rows=None):
        """``v psi_n`` as rows, ``v`` a function of the grid; of the occupied orbitals or of ``rows``."""
        psi = self.psi if rows is None else _grid_program(self.mesh, self.grid)(rows, self.index)
        return _local_program(self.mesh, self.grid)(psi, self.put(v.reshape(-1)), self.index)

    def hessian(self, x):
        y, density = _hessian_program(self.mesh, self.grid, self.blat, self.slab)(
            x, self.psi, self.index, self.kinetic, self.k_crys, self.energy, self.live, self.ham,
            self.kernel, self.scale)
        return self.empty(y), density

    def solve(self, rhs, density, charge=None, *, tol: float = 1.0e-7,
              max_steps: int = 200) -> tuple:
        """``z`` as rows, its density ``n_z`` and ``(steps, relative residual)``.

        ``rhs`` are the rows ``R_i``, ``density`` is ``n_e`` on the grid (plain sums over points).
        ``charge`` is the density of explicit terms that see the Hartree potential alone.
        """
        charge = np.zeros(density.shape) if charge is None else charge
        source = _source_program(self.mesh, self.grid, self.blat, self.slab)(
            self.psi, self.put(density.reshape(self.grid)), self.put(charge.reshape(self.grid)),
            self.index, self.kernel, self.scale)
        r = -1.0 * self.empty(rhs + source)
        x, size = jnp.zeros_like(r), self.dot(r, r)
        first, steps = size, 0
        if first == 0.0:
            return x, np.zeros(density.shape), (0, 0.0)
        y = self.empty(r * self.inverse)
        p, old = y, self.dot(r, y)
        while size > tol**2 * first and steps < max_steps:
            q, _ = self.hessian(p)
            curvature = self.dot(p, q)
            if not curvature > 0.0:
                raise ValueError(
                    "GATE rpa_relaxation_stable: got: a direction of negative curvature; want: a "
                    "DFT ground state that is a minimum; why: the response equation has no other "
                    "solution by conjugate gradients; fix: converge the SCF run on the k grid of "
                    "the WFN.")
            step = old / curvature
            x, r = x + step * p, r - step * q
            y = self.empty(r * self.inverse)
            new, size, steps = self.dot(r, y), self.dot(r, r), steps + 1
            p, old = y + (new / old) * p, new
        if size > tol**2 * first:
            raise ValueError(
                f"GATE rpa_relaxation_converged: got: a residual of {np.sqrt(size / first):.1e} "
                f"after {steps} steps; want: {tol:.0e}; why: every force component uses this "
                "response; fix: check the gap of the DFT run.")
        _, n_z = self.hessian(x)
        return x, np.asarray(here(n_z)).reshape(-1), (steps, float(np.sqrt(size / first)))

    def pairs(self, left, right, moved) -> tuple:
        """``(density (n_r,), dE/dR (n_at, 3))`` of ``sum_n 2 Re <left_n|V_ion|right_n>``.

        The second is the nonlocal part alone; the density waits for the local one.
        """
        density, grad = _pair_program(self.mesh, self.grid)(
            left, right, self.index, self.k_crys, self.ham.projectors, moved)
        return np.asarray(here(density)), (
            np.zeros((0, 3)) if moved is None else self.crystal.in_wfn_order(here(grad)))

    def local_gradient(self, density, charge=None, core=0.0) -> np.ndarray:
        """``dE/dR`` of ``sum_r (density + charge) dV``, ``V`` the local ionic potential.

        The xc potential, which moves with the core charge, is seen by ``density`` alone.  ``core`` is
        a function of the grid that sees that charge itself: ``sum_r core drho_core``."""
        from psp.ionic_gspace import ionic_gradient
        weight = jnp.asarray(density.reshape(self.grid))
        kernel = jax.tree.map(here, self.kernel)
        core = core + linear_potential(weight, kernel, blat=self.blat, slab=self.slab, only="xc")
        if charge is not None:
            weight = weight + jnp.asarray(charge.reshape(self.grid))
        return ionic_gradient(self.wfn, self.crystal.mean_field[1], self.grid, weight, core,
                              truncation_2d=self.slab)
