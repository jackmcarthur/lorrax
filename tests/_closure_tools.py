"""A small closure for unit tests: a few orbitals, atoms and tables, and its value written out from the definition.

``closure_problem`` makes the numbers, ``exact_value`` the energy

    sum_n w_n { sum_IJ int T_IJ(r) Re conj(g_I) g_J
                + sum_a sum_(kappa m) sum_uv D_(kappa m)^uv(e_ref - e_n) <phi_u b_x| P_kappa |b_y phi_v> C^m_xy / n_r^2 }

on one device, with both orbitals on every point of the spheres.  ``phi_0 = psi`` and ``phi_1 = (H - e) psi``.  JAX
differentiates it, so the distributed programs of :mod:`gw.band_tail_electrons` have an independent reference.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.gvec_fft_box import gvec_inversion_partner
from gw import band_tail_electrons as bte, band_tail_fields as btf, band_tail_moments as btm
from gw.band_tail_orbitals import load_orbital_blocks, sharded_projectors_from_host

CART = np.array([[0.82, 0.05, 0.0], [0.03, 0.79, -0.04], [0.0, 0.02, 0.85]], dtype=np.float64)
#: ``(kappa, m)`` and what stands there between (psi, psi), (psi, phi_1) and (phi_1, phi_1) for ``s = e_ref - e``.
POWERS = (((1, 1), lambda s: (1.0, 0.0, 0.0)), ((2, 1), lambda s: (2.0 * s, -1.0, 0.0)), ((2, 2), lambda s: (1.0, 0.0, 0.0)),
          ((3, 1), lambda s: (3.0 * s * s, -2.0 * s, 1.0)), ((3, 2), lambda s: (3.0 * s, -1.0, 0.0)),
          ((3, 3), lambda s: (1.0, 0.0, 0.0)))


# ---------------------------------------------------------------------------
# Arrays on a mesh
# ---------------------------------------------------------------------------

def put(mesh, x, spec=P()):
    return jax.tree.map(
        lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)), x)


def by_atom(mesh, x):
    """Blocks of atoms split over the ranks, zeros behind the last atom."""
    x = btf._pad_leading_to_mesh(np.asarray(x), int(mesh.size), 0)
    return put(mesh, x, P(("x", "y"), *(None,) * (x.ndim - 1)))


def moments(mesh, plan, block, paired, f, waves, sets, atoms):
    """Moments of the tables with the atoms on top, as :meth:`gw.band_tail.Potentials.closure` adds them."""
    made = btf.moment_program(mesh, plan, block, paired, len(sets))(f, waves, tuple(sets))
    if atoms is None:
        return made
    on_atoms = btf.atom_projection_program(mesh, plan, block, paired)(f, waves, atoms.index, atoms.basis)
    return btf.atom_moments_program(mesh, len(sets))(made, on_atoms, tuple(x.kernel for x in sets))


def pulls(mesh, plan, block, paired, f, s, waves, crystal, n_rows: int | None = None, acc=None):
    """The accumulated table and kernels of one q as :meth:`gw.band_tail.Potentials.pull` makes them, ``n_rows`` fields
    of every rank at a time (all if None)."""
    n_rank = int(f.shape[1]) // int(mesh.size)
    n_rows = n_rank if n_rows is None else n_rows
    acc = btf.empty_pull_for_crystal(mesh, crystal, plan=plan) if acc is None else acc
    for start in range(0, n_rank, n_rows):
        acc = btf.pull_program(mesh, plan, block, paired, n_rows)(acc, f, s, waves, put(mesh, np.int32(start)))
    if crystal.atoms is None:
        return acc
    on_atoms = btf.atom_projection_program(mesh, plan, block, paired)(f, waves, crystal.atoms.index, crystal.atoms.basis)
    return replace(acc, kernel=btf.atom_pulls_program(mesh)(acc.kernel, on_atoms, s[1:]))


# ---------------------------------------------------------------------------
# The problem
# ---------------------------------------------------------------------------

def hermitian(rng, shape, real: bool):
    x = rng.standard_normal(shape) + (0.0 if real else 1j * rng.standard_normal(shape))
    return 0.5 * (x + np.conj(np.swapaxes(x, -1, -2)))


def closure_problem(mesh, *, grid=(7, 7, 7), n_k: int = 2, n_b: int = 12, nspinor: int = 1, n_at: int = 5, n_s: int = 9,
                    n_beta: int = 2, real_gamma: bool = False, g_bound: int = 1, table: bool = True,
                    seed: int = 0) -> SimpleNamespace:
    """Orbitals, potential, atoms and (``table``) one genuine table of pulled fields, as numpy arrays and on ``mesh``.

    The bases of the spheres are complete on their live points (the second sphere has two points less), so that the
    matrices ``P_kappa`` are symmetric; so are the local functions ``tilde``, which then hold any orbital.
    """
    rng, n_r = np.random.default_rng(seed), int(np.prod(grid))
    n_k = 1 if real_gamma else n_k
    k_crys = np.zeros((1, 3)) if real_gamma else np.array([[0.0, 0.0, 0.0], [0.25, -0.15, 0.1]])[-n_k:]
    span = range(-g_bound, g_bound + 1)
    g_wave = np.array([(i, j, k) for i in span for j in span for k in span], dtype=np.int32)
    _, keep = np.unique(np.ravel_multi_index(tuple((g_wave % np.asarray(grid)).T), grid), return_index=True)
    g_wave = g_wave[np.sort(keep)]
    n_g = len(g_wave) + (0 if real_gamma else 2)                    # two places behind the last wave
    g, live = np.zeros((n_k, n_g, 3), np.int32), np.zeros((n_k, n_g), bool)
    g[:, :len(g_wave)], live[:, :len(g_wave)] = g_wave, True
    plan = SphereBoxPlan.from_gvecs_3d(g, grid, mask=live)
    box = np.where(live, np.ravel_multi_index(tuple(np.moveaxis(g % np.asarray(grid), -1, 0)), grid), n_r + np.arange(n_g))
    partner = gvec_inversion_partner(g_wave, grid, require_complete=True)[None].astype(np.int32) if real_gamma else None
    coeff = (rng.standard_normal((n_k, n_b, nspinor, n_g)) + 1j * rng.standard_normal((n_k, n_b, nspinor, n_g)))
    coeff = coeff * live[:, None, None]
    if real_gamma:
        coeff = 0.5 * (coeff + np.conj(coeff[..., partner[0]]))
    coeff /= np.sqrt(np.sum(np.abs(coeff) ** 2, axis=(-1, -2), keepdims=True))
    count = np.array([n_s - 2 * (a == 1) for a in range(n_at)], np.int32)
    index, position = np.zeros((n_at, n_s), np.int32), np.zeros((n_at, n_s, 3))
    basis, tilde = np.zeros((n_at, n_s, n_s)), np.zeros((n_at, n_s, n_s))
    beta, b = np.zeros((n_at, n_beta, n_s)), np.zeros((n_at, 3 * n_beta, n_s))
    for a, m in enumerate(count):
        index[a, :m] = np.r_[0:3, rng.choice(np.arange(3, n_r), size=m - 3, replace=False)]       # three common points
        position[a, :m] = rng.uniform(-0.35, 0.35, size=(m, 3))
        basis[a, :m, :m] = np.linalg.qr(rng.standard_normal((m, m)))[0]
        tilde[a, :m, :m] = np.linalg.qr(rng.standard_normal((m, m)))[0]
        beta[a, :, :m] = 0.2 * rng.standard_normal((n_beta, m))
        b[a, :, :m] = 0.3 * rng.standard_normal((3 * n_beta, m))
    coupling = 0.25 * _coupling(rng, (n_at,), nspinor, n_beta)
    c_spin = 0.2 * _coupling(rng, (n_at, 3), nspinor, 3 * n_beta)
    c = np.asarray(jax.vmap(bte.real_coupling)(jnp.asarray(c_spin)))
    # The value holds 1 / n_r^2; without it the atoms weigh as much as the table.
    half = n_r**2 * np.einsum("asp,akpr->askr", basis, _on_live(hermitian(rng, (n_at, 3, n_s, n_s), True), count))
    pb = SimpleNamespace(
        rng=rng, mesh=mesh, grid=grid, n_r=n_r, n_k=n_k, n_b=n_b, nspinor=nspinor, n_g=n_g, n_at=n_at, n_s=n_s,
        real_gamma=real_gamma, plan=plan, k_crys=k_crys, g=g, live=live, g_wave=g_wave, box=box.astype(np.int32),
        compact=plan.compact_box_index_np(box).astype(np.int32), partner=partner, coeff=coeff,
        energy=rng.uniform(-0.4, 0.9, (n_k, n_b)), weight=rng.uniform(0.2, 1.0, (n_k, n_b)), e_ref=1.25,
        v=0.25 * rng.standard_normal(grid), cart=CART, g_cart=btm.box_momenta(grid, CART), index=index, position=position,
        count=count, basis=basis, tilde=tilde, beta=beta, coupling=coupling, b=b, c=c, c_spin=c_spin, half=half,
        constant=0.01 * n_r**2 * rng.standard_normal((3, n_r)), cover=btm.cover_table(index, count, n_r))
    pb.g_grid = btf.S2ZetaGrid.from_cutoff(grid, CART, 1.0, int(mesh.size), force_full_box=True)
    pb.g_tables = pb.g_grid.device_tables(mesh)
    if table:
        pb.table_g = _pulled_table(pb)
        pb.table = 0.05 * np.asarray(btf.expand_table_g_to_rbox_program(mesh, pb.g_grid)(pb.table_g, pb.g_tables))[0]
    return pb


def _coupling(rng, lead, nspinor: int, n: int):
    """Hermitian ``(*lead, s, t, x, y)``, real without spin."""
    x = hermitian(rng, (*lead, nspinor * n, nspinor * n), nspinor == 1).reshape(*lead, nspinor, n, nspinor, n)
    return np.moveaxis(x, -2, -3).astype(np.complex128)


def _on_live(h, count):
    for a, m in enumerate(count):
        h[a, :, m:], h[a, :, :, m:] = 0.0, 0.0
    return h


def _pulled_table(pb):
    """``table_g`` of random fields at one q: its channels are related as those of any pull."""
    rng, mesh, n_mu = pb.rng, pb.mesh, 8
    plan = SphereBoxPlan.from_gvecs(*pb.g_wave.T, pb.grid)
    waves, paired = btf.make_waves(
        np.array([0.2, -0.1, 0.15]), pb.g_wave, np.ones(len(pb.g_wave), bool), cart=CART, plan=plan)
    f = rng.standard_normal((n_mu, len(pb.g_wave))) + 1j * rng.standard_normal((n_mu, len(pb.g_wave)))
    crystal = SimpleNamespace(g_grid=pb.g_grid, g_tables=pb.g_tables, atoms=None, grid=pb.grid)
    acc = pulls(mesh, plan, 2, paired, put(mesh, f[None], P(None, ("x", "y"), None)),
                put(mesh, hermitian(rng, (4, n_mu, n_mu), False), P(None, "x", "y")), put(mesh, waves), crystal)
    return btf.finish_and_fold_pull_g_program(mesh, pb.g_grid, False)(acc, None, 1.8)[0]


# ---------------------------------------------------------------------------
# The value from the definition, and its slopes
# ---------------------------------------------------------------------------

def exact_value(pb, coeff, energy, v, beta, b, c, *, table: bool, atoms: bool):
    """The energy of the module docstring; ``c`` as :func:`gw.band_tail_electrons.real_coupling` writes it."""
    projectors = btm.Projectors(*(jnp.asarray(x) for x in (pb.index, pb.position)), beta,
                                jnp.asarray(pb.coupling), jnp.asarray(pb.cover))
    ham = btm.Hamiltonian(jnp.asarray(pb.g_cart), jnp.asarray(pb.cart), v, projectors)
    basis, live = jnp.asarray(pb.basis), jnp.asarray(np.any(pb.basis != 0.0, axis=2) * 1.0)
    flat = pb.n_r * jnp.moveaxis(jnp.asarray(pb.constant)[:, pb.index], 0, 1) * live[:, None]                # (a, 3, s)
    between = jnp.einsum("askr,atr->akst", jnp.asarray(pb.half), basis) + 0.5 * (
        flat[..., None] * live[:, None, None] + live[:, None, :, None] * flat[:, :, None])
    total = 0.0
    for k in range(pb.n_k):
        g = btm.orbital_functions(coeff[k] * jnp.asarray(pb.live[k]), jnp.asarray(pb.box[k]), jnp.asarray(pb.k_crys[k]),
                                  energy[k], ham)
        w, s = jnp.asarray(pb.weight[k]), pb.e_ref - energy[k]
        if table:
            total += jnp.sum(w * jnp.einsum("ijr,insr,jnsr->n", jnp.asarray(pb.table), jnp.conj(g[:btm.N_LEFT]), g).real)
        if not atoms:
            continue
        phase = jnp.exp(2j * jnp.pi * jnp.asarray(pb.position) @ jnp.asarray(pb.k_crys[k]))
        phi = jnp.stack([g[0], btm.remainder(g)])[..., jnp.asarray(pb.index)] * phase        # (u, n, spin, a, s)
        phi = jnp.concatenate([phi.real, phi.imag], axis=2)                                  # (u, n, p, a, s)
        mixed = int(c.shape[2])                                                              # parts the coupling mixes
        phi = phi.reshape(2, pb.n_b, phi.shape[2] // mixed, mixed, *phi.shape[3:])
        for (kappa, m), of_energy in POWERS:
            form = jnp.einsum("unqpas,axs,apoxy,ast,ayt,wnqoat->uwn", phi, b, c[:, m - 1], between[:, kappa - 1], b, phi)
            d = of_energy(s)
            total += jnp.sum(w * (d[0] * form[0, 0] + d[1] * (form[0, 1] + form[1, 0]) + d[2] * form[1, 1])) / pb.n_r**2
    return total


def exact_slopes(pb, *, table: bool, atoms: bool) -> dict:
    """The value and what the programs return for it, from JAX's derivatives of :func:`exact_value`."""
    f = partial(exact_value, pb, table=table, atoms=atoms)
    at = tuple(jnp.asarray(x) for x in (pb.coeff, pb.energy, pb.v, pb.beta, pb.b, pb.c))
    gradient = jax.jit(jax.value_and_grad(lambda c, e, *rest: f(c, e, *rest), argnums=(0, 2, 3, 4, 5)))
    (value, slopes), (_, moved) = jax.jvp(lambda e: gradient(at[0], e, *at[2:]), (at[1],), (jnp.ones_like(at[1]),))
    inside = (np.arange(pb.n_s) < pb.count[:, None])[:, None]
    beta_bar, b_bar = (np.where(inside, x, 0.0) for x in slopes[2:4])
    return dict(value=float(value), opened=as_ket(pb, slopes[0]), slope=as_ket(pb, moved[0]), v_bar=np.asarray(slopes[1]),
                beta_bar=beta_bar, b_bar=b_bar, c_bar=np.asarray(slopes[4]))


def as_ket(pb, g):
    """``open`` with ``df = 2 Re <dc|open>`` from JAX's slope; its even part where the orbitals are real functions."""
    g = 0.5 * np.conj(np.asarray(g)).reshape(pb.n_k, pb.n_b, -1)
    return 0.5 * (g + np.conj(g[..., pb.partner[0]])) if pb.real_gamma else g


# ---------------------------------------------------------------------------
# The same from the programs
# ---------------------------------------------------------------------------

def hamiltonian(pb, *, v=None, beta=None, cover: bool = True) -> btm.Hamiltonian:
    """With the projectors on their ranks; ``cover``: spheres add up through the table of all atoms at a grid point."""
    mesh = pb.mesh
    projectors = sharded_projectors_from_host(
        pb.index, pb.position, pb.beta if beta is None else beta, pb.coupling, pb.count, mesh=mesh,
        couplings_is_real=(pb.nspinor == 1), n_r=pb.n_r if cover else None)
    return btm.Hamiltonian(put(mesh, pb.g_cart), put(mesh, pb.cart), put(mesh, pb.v if v is None else v), projectors)


def operands(pb, *, coeff=None, energy=None, **changed) -> tuple:
    """``(rows, index, k, energies, weights, Hamiltonian)`` on the mesh."""
    mesh, rows = pb.mesh, (pb.coeff if coeff is None else coeff).reshape(pb.n_k, pb.n_b, -1)
    return (put(mesh, rows, P(None, ("x", "y"), None)), put(mesh, pb.compact), put(mesh, pb.k_crys),
            put(mesh, pb.energy if energy is None else energy), put(mesh, pb.weight), hamiltonian(pb, **changed))


def orbital_blocks(pb, width: int | None = None):
    """The orbitals of ``pb`` as the band tail loads them, ``width`` of a rank per step."""
    wfn = SimpleNamespace(
        nspinor=pb.nspinor, kvecs=lambda k="full_bz": pb.k_crys, box_index=lambda k="full_bz": pb.box,
        load_process_local=lambda *, bands, k, as_numpy=True: pb.coeff[np.asarray(k, dtype=np.int32), slice(*bands)])
    return load_orbital_blocks(wfn, pb.energy, mesh=pb.mesh, grid=pb.grid, per_orbital_bytes=1.0,
                               cap_bytes=None if width is None else float(width), k_spec="full_bz")


def how(pb) -> dict:
    return dict(plan=pb.plan, real_gamma=pb.real_gamma, partner=None if pb.partner is None else put(pb.mesh, pb.partner))


def _found(pb, value, opened, slope, v_bar, beta_bar, **more) -> dict:                          # nothing behind the last atom
    beta_bar = np.asarray(beta_bar)
    assert not beta_bar[pb.n_at:].any()
    return dict(value=value, opened=np.asarray(opened), slope=np.asarray(slope), v_bar=np.asarray(v_bar),
                beta_bar=beta_bar[:pb.n_at], **more)


def table_slopes(pb, table, *, changed=None, **options) -> dict:
    """:func:`gw.band_tail_electrons.closure_orbital_pull` for one table."""
    (opened, slope), (v_bar, beta_bar, value) = bte.closure_orbital_pull(
        pb.mesh, *operands(pb, **(changed or {})), table, **how(pb), **options)
    return _found(pb, float(value), opened, slope, v_bar, beta_bar)


def atom_slopes(pb, count: int | None = None, *, b=None, c=None, changed=None) -> dict:
    """``rho``, the matrices of the atoms and the backward pass, ``count`` atoms of every rank at a time."""
    mesh = pb.mesh
    on_mesh, e_ref = operands(pb, **(changed or {})), put(mesh, np.float64(pb.e_ref))
    b, c = pb.b if b is None else b, pb.c if c is None else c
    local = pb.tilde * np.asarray(btm._envelope_weights(jnp.asarray(b)))[:, None]
    index, position, basis, local, b, c, half = (by_atom(mesh, x) for x in (
        pb.index, pb.position, pb.basis, local, b, c, pb.half))
    n_own = int(index.shape[0]) // int(mesh.size)
    count = n_own if count is None else count
    assert n_own % count == 0
    total, b_bar, c_bar = None, np.zeros(b.shape), np.zeros(c.shape)
    for start in range(0, n_own, count):
        first = put(mesh, np.int32(start))                          # here also the place in ``half``
        on_atoms = partial(bte.closure_on_atoms, mesh, *on_mesh, e_ref, first, count, (index, position, local),
                           int(c.shape[2]), **how(pb))
        mine = (np.arange(int(mesh.size))[:, None] * n_own + start + np.arange(count)).reshape(-1)
        x, b_part, c_part, value = bte.atom_matrices_program(mesh, pb.n_r, count)(
            first, first, half, put(mesh, pb.constant), index, basis, b, c, local, on_atoms())
        (opened, slope), (v_bar, beta_bar) = on_atoms(x=x)
        b_bar[mine], c_bar[mine] = np.asarray(b_part), np.asarray(c_part)
        found = [np.asarray(a) for a in (np.sum(np.asarray(value)), opened, slope, v_bar, beta_bar)]
        total = found if total is None else [a + b_ for a, b_ in zip(total, found)]
    assert not b_bar[pb.n_at:].any() and not c_bar[pb.n_at:].any()
    return _found(pb, float(total[0]), *total[1:], b_bar=b_bar[:pb.n_at], c_bar=c_bar[:pb.n_at])


def assert_same(got: dict, want: dict, tol: float, label: str = "") -> None:
    """All of ``got`` equals ``want`` within ``tol`` of the largest element."""
    for name, a in got.items():
        scale = float(np.max(np.abs(want[name])))
        assert scale > 0.0, name
        np.testing.assert_allclose(a, want[name], rtol=0.0, atol=tol * scale, err_msg=f"{label} {name}")
