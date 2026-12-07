"""Consolidated LORRAX test suite: ``tests/unit/test_unit_metals_and_vcoul.py``.

Covers: test_metal_head_free_electron, test_metal_static_fold, test_semicore_floor_metal, test_sc_head_update_default, test_slab_q0_screened_cpu, test_srlr_aniso_fit_cpu.
"""

# ==========================================================================
# Source: tests/test_metal_head_free_electron.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest

A = 1.0                      # bohr; Omega = A^3
KF = 1.5                     # bohr^-1, inside the zone (half-width pi / A)


def _measure(kgrid):
    """``(kappa_TF^2, D)`` of the parabolic band from the head's table on ``kgrid``."""
    from gw.fermi_surface import metal_head_surface_weights
    n = np.array(kgrid)
    grid = np.stack(np.meshgrid(*[np.arange(m) / m for m in n], indexing="ij"), -1).reshape(-1, 3)
    crys = (grid + 0.5) % 1.0 - 0.5                        # crystal k in [-1/2, 1/2)
    bvec = 2.0 * np.pi / A * np.eye(3)
    k = crys @ bvec
    energies = np.sum(k * k, axis=1)[:, None]              # E = |k|^2 (Ry), one band
    nk, omega, capacity = crys.shape[0], A ** 3, 2.0
    sym = SimpleNamespace(unfolded_kpts=crys, irr_idx_k=np.arange(nk))
    w = metal_head_surface_weights(energies, KF ** 2, sym=sym, kgrid=kgrid, bvec_cart=bvec)
    assert w.shape == (nk, 1) and np.all(w >= 0.0)
    kappa2 = 8.0 * np.pi * capacity * float(w.sum()) / nk / omega
    v = 2.0 * k                                            # dE/dk, Ry bohr
    D = capacity / (omega * nk) * np.einsum("k,ka,kb->ab", w[:, 0], v, v)
    return kappa2, D


def test_thomas_fermi_and_plasma_frequency_free_electrons():
    from common import RYD_TO_EV
    kappa2_exact = 4.0 * KF / np.pi
    n = KF ** 3 / (3.0 * np.pi ** 2)
    errors = []
    for g in (12, 24):
        kappa2, D = _measure((g, g, g))
        assert np.max(np.abs(D - np.diag(np.diag(D)))) < 1e-10 * np.max(np.diag(D))
        errors.append((abs(kappa2 / kappa2_exact - 1.0), float(np.max(np.abs(np.diag(D) / (2 * n) - 1.0)))))
    (k12, d12), (k24, d24) = errors
    assert k24 < k12 and d24 < d12                          # converges with the grid
    assert k24 < 0.015 and d24 < 0.015
    _, D = _measure((24, 24, 24))
    omega_p = np.sqrt(8.0 * np.pi * np.diag(D)) * RYD_TO_EV
    assert omega_p == pytest.approx(np.sqrt(16.0 * np.pi * n) * RYD_TO_EV, rel=0.01)


def test_na_density_plasma_frequency():
    """The free-electron plasma frequency at sodium's density, the comparator the logs quote."""
    from common import RYD_TO_EV
    rs = 3.93
    n = 3.0 / (4.0 * np.pi * rs ** 3)                      # bohr^-3
    assert np.sqrt(16.0 * np.pi * n) * RYD_TO_EV == pytest.approx(6.05, abs=0.01)


# ==========================================================================
# Source: tests/test_metal_static_fold.py
# ==========================================================================
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

jax.config.update("jax_enable_x64", True)

NK, NS, NB, OMEGA = 2, 1, 2, 40.0
#: Two bands with Fermi-surface weights at two k; one state is off the surface.
SURFACE = np.array([[0.7, 0.0], [0.3, 1.1]])


def _meshes():
    out = [(Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y")), 3)]
    if len(jax.devices()) >= 4:
        out.append((Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y")), 4))
    return out


def _toy(mu, seed=3):
    """psi, a PD bare V, an NSD interband body and W_inter = (V^-1 - B_inter)^-1."""
    rng = np.random.default_rng(seed)
    psi = (rng.normal(size=(NK, NS, mu, NB))
           + 1j * rng.normal(size=(NK, NS, mu, NB))).astype(np.complex128)
    M = rng.normal(size=(mu, mu))
    V = M @ M.T + 8.0 * np.eye(mu)
    A = rng.normal(size=(mu, 2))
    B_inter = -0.05 * A @ A.T
    W_inter = np.linalg.inv(np.linalg.inv(V) - B_inter)
    return psi, V, B_inter, W_inter


def _face(psi):
    return SimpleNamespace(layout="face", psi_mun=jnp.asarray(psi),
                           psi_nmu=jnp.asarray(psi.transpose(0, 3, 1, 2)),
                           enk=None, occ=None, slices=None, green_parent=None)


def _parents_only(psi, mu, n_shards):
    """Four full-k rows from NK parents in two operation classes (identity and
    a swap of the first two centroids of every shard, shard-local as the
    orbit-packed carrier); returns the bundle and the rows' densities."""
    loc = mu // n_shards
    ident = np.tile(np.arange(loc), n_shards)
    swap = ident.copy()
    swap[0::loc], swap[1::loc] = ident[1::loc], ident[0::loc]
    local_perm = np.stack([ident, swap]).astype(np.int32)
    irr_idx = np.array([0, 1, 0, 1])
    class_of_row = np.array([0, 0, 1, 1], dtype=np.int32)
    plan = SimpleNamespace(
        irr_idx=irr_idx, n_parent=NK, n_full=4,
        operation_classes=lambda: SimpleNamespace(
            ops=np.arange(2), class_of_row=class_of_row, local_perm=local_perm))
    parent = SimpleNamespace(**vars(_face(psi)), plan=plan)
    wfns = SimpleNamespace(layout="face", psi_mun=None, psi_nmu=None,
                           slices=None, green_parent=parent)
    u = np.sum(np.abs(psi) ** 2, axis=1)                        # (NK, mu, NB)
    shard = (np.arange(mu) // loc) * loc
    rows = np.stack([u[irr_idx[r]][shard + local_perm[class_of_row[r]]]
                     for r in range(4)])                        # (4, mu, NB)
    return wfns, rows


def _response(wfns, surface, mesh, mu, nk):
    """The static row's Fermi-surface block, from its one owner."""
    from gw.qsgw_head import _metal_static_head
    meta = SimpleNamespace(nk_tot=nk, cell_volume=OMEGA)
    config = SimpleNamespace(mpa=SimpleNamespace(metal_origin_shift_ry=None))
    kappa2, Y, Z, chi_fs = _metal_static_head(
        wfns, surface, (0j,), mesh=mesh, meta=meta, config=config,
        nb_logical=NB, nspin=1, nspinor=NS)
    return SimpleNamespace(static_kappa2_bohr2=kappa2, static_Y_x=Y, static_Z_y=Z,
                           static_chi_fs=chi_fs)


def _meta(nk, mu):
    return SimpleNamespace(nk_tot=nk, n_rmu=mu, mu_solve_extent=mu, mu_basis=None,
                           nspinor_wfnfile=NS, nspin=1, cell_volume=OMEGA)


def _config():
    from gw.gw_config import HeadCorrection
    return SimpleNamespace(backend=SimpleNamespace(w_dyson_solver="local"),
                           head=SimpleNamespace(correction=HeadCorrection.FULL),
                           mpa=SimpleNamespace(metal_origin_shift_ry=None))


def _schur(u, surface, V, B_inter, nk):
    """Exact static fold of [h, y^T; y, B_inter + B_FS] through (V^-1 - B)^-1."""
    C = 2.0 / nk
    h = -C * np.sum(surface) / OMEGA
    y = -C * np.einsum("kn,kmn->m", surface, u)
    B_fs = -C * np.einsum("kn,kmn,kvn->mv", surface, u, u)
    W = np.linalg.inv(np.linalg.inv(V) - B_inter - B_fs)
    full = np.block([[np.array([[h]]), y[None] / np.sqrt(OMEGA)],
                     [y[:, None] / np.sqrt(OMEGA), B_inter + B_fs]])
    assert np.linalg.eigvalsh(full).max() < 1e-12          # one NSD static chi0
    return B_fs, y, -8.0 * np.pi * (h + y @ W @ y / OMEGA)


@pytest.mark.parametrize("parents", [False, True])
@pytest.mark.parametrize("mesh_mu", _meshes(), ids=lambda m: f"mesh{m[0].devices.size}")
def test_static_fold_is_schur_complement(mesh_mu, parents):
    from gw.qsgw_head import (_fold_static_kappa2, metal_static_gamma_body,
                              static_intraband_body_sharded)
    mesh, mu = mesh_mu
    psi, V, B_inter, W_inter = _toy(mu)
    if parents:
        wfns, u = _parents_only(psi, mu, mesh.devices.shape[0])
        surface = np.concatenate([SURFACE, SURFACE[::-1]])      # (4 rows, NB)
    else:
        wfns, u, surface = _face(psi), np.sum(np.abs(psi) ** 2, axis=1), SURFACE
    nk = surface.shape[0]
    B_fs, y, kappa2_exact = _schur(u, surface, V, B_inter, nk)

    body = static_intraband_body_sharded(wfns, surface, mesh=mesh, nb_logical=NB,
                                         nk_tot=nk, nspin=1, nspinor=NS)
    np.testing.assert_allclose(np.asarray(body)[0], B_fs, rtol=0, atol=1e-12)
    response = _response(wfns, surface, mesh, mu, nk)
    np.testing.assert_allclose(np.asarray(response.static_Y_x), y, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(response.static_chi_fs)[0], B_fs, rtol=0, atol=1e-12)

    meta, config = _meta(nk, mu), _config()
    W_fs = metal_static_gamma_body(jnp.asarray(W_inter, jnp.complex128)[None], response,
                                   meta=meta, config=config, mesh=mesh)
    kappa2 = _fold_static_kappa2(response, W_fs[0], OMEGA, mesh)
    assert kappa2_exact > 0.0
    assert kappa2 == pytest.approx(kappa2_exact, rel=1e-10)
    assert kappa2 <= response.static_kappa2_bohr2 * (1 + 1e-12)

    # The tangential route before the fix: the intraband wings over the
    # interband body.  Its "fold" is no Schur complement and goes negative.
    C = 2.0 / nk
    unfolded = -8.0 * np.pi * (-C * np.sum(surface) / OMEGA + y @ W_inter @ y / OMEGA)
    assert unfolded < 0.0 < kappa2_exact
    with pytest.raises(ValueError, match="nonphysical screening"):
        _fold_static_kappa2(response, jnp.asarray(W_inter, jnp.complex128), OMEGA, mesh)


def _route_response(wfns, surface, mesh, mu, nk, *, metal):
    """A two-row head response: the static row (z = 0) and one dynamic row."""
    rng = np.random.default_rng(11)
    static = _response(wfns, surface, mesh, mu, nk)
    S = np.stack([-0.01 * np.eye(3), -0.02 * np.eye(3)]).astype(np.complex128)
    Y = 0.05 * (rng.normal(size=(2, 3, mu)) + 1j * rng.normal(size=(2, 3, mu)))
    return SimpleNamespace(
        omegas=(0j, 0.5j), S_direct=jnp.asarray(S), Y_x=jnp.asarray(Y),
        Z_y=jnp.asarray(np.conj(np.swapaxes(Y, 1, 2))), fold_scale=None,
        static_kappa2_bohr2=static.static_kappa2_bohr2 if metal else None,
        static_Y_x=static.static_Y_x, static_Z_y=static.static_Z_y,
        static_chi_fs=static.static_chi_fs if metal else None,
        drude_tensor=np.eye(3) if metal else None,
        fermi_surface=object() if metal else None)


@pytest.mark.parametrize("mesh_mu", _meshes(), ids=lambda m: f"mesh{m[0].devices.size}")
def test_every_route_dresses_the_static_row(mesh_mu):
    """The common fold owner dresses a metal's static row from the raw Gamma body.

    Every route hands ``iteration_head_sample_terms`` its own Gamma body: the
    tangential model at z = 0 and the MPA origin sample are both q = 0 pair
    sums (no diagonal pairs).  On main 46e3f9780 only the tangential route
    dressed it, upstream; the MPA static row folded ``W_inter`` and refused.
    """
    from gw.head_correction import fold_cartesian_head_wings_sharded
    from gw.qsgw_head import iteration_head_sample_terms, metal_static_gamma_body
    mesh, mu = mesh_mu
    psi, V, B_inter, W_inter = _toy(mu)
    wfns, u, surface = _face(psi), np.sum(np.abs(psi) ** 2, axis=1), SURFACE
    nk = surface.shape[0]
    _, _, kappa2_exact = _schur(u, surface, V, B_inter, nk)
    response = _route_response(wfns, surface, mesh, mu, nk, metal=True)
    meta, config = _meta(nk, mu), _config()
    W = jnp.asarray(W_inter, jnp.complex128)

    static = iteration_head_sample_terms(response, 0, W, meta=meta, config=config, mesh=mesh)
    assert static["static_row"]
    assert static["static_kappa2"] == pytest.approx(kappa2_exact, rel=1e-10)
    assert 0.0 < static["static_kappa2"] <= response.static_kappa2_bohr2 * (1 + 1e-12)
    W_st = metal_static_gamma_body(W[None], response, meta=meta, config=config, mesh=mesh)[0]
    want = fold_cartesian_head_wings_sharded(response.S_direct[0], response.Y_x[0], W_st,
                                             response.Z_y[0], OMEGA, mesh_xy=mesh)
    np.testing.assert_allclose(static["S_effective"], np.asarray(want), rtol=0, atol=1e-13)

    dynamic = iteration_head_sample_terms(response, 1, W, meta=meta, config=config, mesh=mesh)
    assert not dynamic["static_row"]
    plain = fold_cartesian_head_wings_sharded(response.S_direct[1], response.Y_x[1], W,
                                              response.Z_y[1], OMEGA, mesh_xy=mesh)
    np.testing.assert_array_equal(dynamic["S_effective"], np.asarray(plain))


@pytest.mark.parametrize("mesh_mu", _meshes(), ids=lambda m: f"mesh{m[0].devices.size}")
def test_insulator_static_row_is_not_dressed(mesh_mu):
    """An insulator's z = 0 row folds the body it is given, bit for bit."""
    from gw.head_correction import fold_cartesian_head_wings_sharded
    from gw.qsgw_head import iteration_head_sample_terms
    mesh, mu = mesh_mu
    psi, _, _, W_inter = _toy(mu)
    wfns, surface = _face(psi), SURFACE
    response = _route_response(wfns, surface, mesh, mu, surface.shape[0], metal=False)
    W = jnp.asarray(W_inter, jnp.complex128)
    terms = iteration_head_sample_terms(response, 0, W, meta=_meta(surface.shape[0], mu),
                                        config=_config(), mesh=mesh)
    plain = fold_cartesian_head_wings_sharded(response.S_direct[0], response.Y_x[0], W,
                                              response.Z_y[0], OMEGA, mesh_xy=mesh)
    assert terms["static_row"] and terms["static_kappa2"] is None
    np.testing.assert_array_equal(terms["S_effective"], np.asarray(plain))


def test_metal_static_row_without_its_block_refuses():
    """A metal static row without ``static_chi_fs`` refuses by name, never folds undressed."""
    from gw.qsgw_head import metal_static_gamma_body
    mesh, mu = _meshes()[0]
    W = jnp.zeros((1, mu, mu), jnp.complex128)
    with pytest.raises(ValueError, match="GATE metal_static_body"):
        metal_static_gamma_body(W, SimpleNamespace(static_chi_fs=None), meta=_meta(2, mu),
                                config=_config(), mesh=mesh)


@pytest.mark.parametrize("mesh_mu", _meshes(), ids=lambda m: f"mesh{m[0].devices.size}")
def test_static_role_swap_is_the_dressed_body(mesh_mu):
    """The static role's Gamma W equals the dressed interband body.

    ``static_fermi_surface_swap`` is ``chi_FS - chi_FS^FD`` with ``-df/dE =
    f (1 - f) / kT`` on the same operands; added to a Matsubara-like Gamma row
    ``chi_inter + chi_FS^FD`` it gives ``(V^-1 - chi_inter - chi_FS)^-1``, which
    is ``metal_static_gamma_body((V^-1 - chi_inter)^-1)`` (Woodbury).
    """
    from gw.qsgw_head import metal_static_gamma_body, static_fermi_surface_swap
    mesh, mu = mesh_mu
    psi, V, B_inter, W_inter = _toy(mu)
    wfns, u, surface = _face(psi), np.sum(np.abs(psi) ** 2, axis=1), SURFACE
    nk = surface.shape[0]
    kT = 0.02
    f = np.array([[0.2, 0.9], [0.55, 0.0]])
    occ = SimpleNamespace(f_kn=f, smearing_family="fd", smearing_width_ry=kT)
    response = _response(wfns, surface, mesh, mu, nk)
    response.static_fs_shape = (NB, 1, NS)
    swap = static_fermi_surface_swap(response, wfns, occ, meta=_meta(nk, mu), mesh=mesh)
    C = 2.0 / nk
    fd = f * (1 - f) / kT
    want = (-C * np.einsum("kn,kmn,kvn->mv", surface, u, u)
            + C * np.einsum("kn,kmn,kvn->mv", fd, u, u))
    np.testing.assert_allclose(np.asarray(swap)[0], want, rtol=0, atol=1e-11)

    B_fd = -C * np.einsum("kn,kmn,kvn->mv", fd, u, u)
    W_swapped = np.linalg.inv(np.linalg.inv(V) - (B_inter + B_fd + np.asarray(swap)[0]))
    W_st = metal_static_gamma_body(jnp.asarray(W_inter, jnp.complex128)[None], response,
                                   meta=_meta(nk, mu), config=_config(), mesh=mesh)
    np.testing.assert_allclose(np.asarray(W_st)[0], W_swapped, rtol=1e-10, atol=1e-12)
    assert static_fermi_surface_swap(None, wfns, occ, meta=_meta(nk, mu), mesh=mesh) is None


# ==========================================================================
# Source: tests/test_semicore_floor_metal.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np

from common.units import RYD_TO_EV
from gw.band_partition import semicore_floor
from gw.efermi import OCCUPATION_CLAMP_TOL_DEFAULT
from gw.gw_init import coarse_class_for_deck


def _fe_like(nk=8):
    k = np.arange(nk)
    semicore = np.array([-5.20, -5.10, -2.70, -2.68, -2.63, -2.61, -2.60, -2.58])
    e = np.empty((nk, 26))
    e[:, :8] = semicore[None, :] + 0.002 * np.cos(2 * np.pi * k / nk)[:, None]
    disp = 0.25 * np.cos(2 * np.pi * k / nk)[:, None]
    e[:, 8:18] = 1.30 + 0.06 * (np.arange(10)[None, :] - 6.0) + disp
    e[:, 18:26] = 2.2 + 0.1 * np.arange(8)[None, :] + 0.5 * disp
    e.sort(axis=1)
    occ = 1.0 / (1.0 + np.exp((e - 1.32) / 0.02))
    occ[:, :8] = 1.0
    occ[:, 18:] = 0.0
    wfn = SimpleNamespace(energies=e[None], nelec=18, occs=occ[None], kweights=np.ones(nk),
                          num_electrons=16.0, occupation_state_capacity=1.0)
    config = SimpleNamespace(nband=26, nval=10, ncond=8, occ_broadening_ry=0.02,
                             occ_smearing_family="fd", occupation_clamp_tol=OCCUPATION_CLAMP_TOL_DEFAULT,
                             sigma=SimpleNamespace(omega_min_ev=None), qp_solver="self_consistent")
    return wfn, config


def test_metal_floor_sits_under_the_window_valence_bottom():
    wfn, config = _fe_like()
    e_ev = wfn.energies[0] * RYD_TO_EV
    coarse = coarse_class_for_deck(config, wfn, print)
    assert coarse.n_coarse == 8 * e_ev.shape[0]            # every 3s/3p state, at every k
    assert e_ev[:, :8].max() < coarse.coarse_floor_ev <= e_ev[:, 8].min() + 1e-9


def test_per_k_count_below_mu_would_split_the_3p_shell():
    # The discriminating precondition: the old per-k reference cuts the 3p shell here.
    wfn, config = _fe_like()
    e_ev = wfn.energies[0] * RYD_TO_EV
    below = np.count_nonzero(e_ev < 1.32 * RYD_TO_EV, axis=1)
    assert below.min() < wfn.nelec
    old = semicore_floor(e_ev, n_below_k=below, nval=10, mu_ev=1.32 * RYD_TO_EV, clip_ev=10.0)
    assert 0 < old.n_coarse < 8 * e_ev.shape[0]


# ==========================================================================
# Source: tests/test_sc_head_update_default.py
# ==========================================================================
from dataclasses import replace

from gw.gw_config import LorraxConfig, uses_metal_direct_drude_head

_SC = """[cohsex]
sys_dim = 3
compute_mode = tangential
qp_solver = self_consistent
number_bands = 30
nval = 4
ncond = 4
"""


def _head(tmp_path, extra):
    path = tmp_path / "gw.in"
    path.write_text(_SC + extra)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                       runtime_platform="cpu",
                                       print_fn=lambda *_a: None)


def test_unnamed_head_update_is_the_same_on_both_representations(tmp_path):
    decks = ("bispinor = false\n", "bispinor = true\nbispinor_gw = bare_transverse\n")
    for deck in decks:
        assert _head(tmp_path, deck).sc.head_update == "off"     # no file at all
    (tmp_path / "dipole.h5").write_bytes(b"")
    assert [_head(tmp_path, d).sc.head_update for d in decks] == ["dft_velocity"] * 2
    (tmp_path / "parallel_transport.h5").write_bytes(b"")
    resolved = [_head(tmp_path, d) for d in decks]
    assert [c.sc.head_update for c in resolved] == ["parallel_transport"] * 2
    assert _head(tmp_path, decks[1] + "sc_head_update = off\n").sc.head_update == "off"
    # A bare_transverse metal (Fermi-Dirac width given) takes dft_velocity
    # unnamed; parallel_transport only when named, and then it is admitted.
    metal = "occ_smearing_width_ry = 0.01\n"
    assert _head(tmp_path, decks[0] + metal).sc.head_update == "parallel_transport"
    assert _head(tmp_path, decks[1] + metal).sc.head_update == "dft_velocity"
    named = _head(tmp_path, decks[1] + metal + "sc_head_update = parallel_transport\n")
    assert named.sc.head_update == "parallel_transport"
    assert uses_metal_direct_drude_head(named)
    assert uses_metal_direct_drude_head(
        replace(resolved[1], sc=replace(resolved[1].sc, head_update="dft_velocity")))


# ==========================================================================
# Source: tests/test_slab_q0_screened_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest


def _hexagonal_cell():
    from vcoul import CoulombGeometry
    real = np.array([[6., 0., 0.], [-3., 3.*np.sqrt(3.), 0.], [0., 0., 23.]])
    return CoulombGeometry(2*np.pi*np.linalg.inv(real).T, np.linalg.det(real))


def _polar_reference(geometry, screening):
    """Independent adaptive polar integral over a regular hexagonal cell."""
    from scipy.integrate import quad
    # The regular mini-lattice WS hexagon has apothem |b1|/(2 Nk).
    apothem = np.linalg.norm(geometry.bvec[0])/6.
    area = 2*np.sqrt(3.)*apothem**2
    zc = np.pi/geometry.bvec[2, 2]

    def angular(phi):
        radius = apothem/np.cos(phi)

        def radial(r):
            if r == 0.:
                return 8*np.pi*zc
            numerator = -np.expm1(-zc*r)
            return 8*np.pi*numerator/(r*(1+8*np.pi*screening*numerator))

        return quad(radial, 0., radius, epsabs=1e-11, epsrel=1e-12)[0]

    return 6*quad(angular, -np.pi/6, np.pi/6, epsabs=1e-10, epsrel=1e-12)[0]/area


def test_shared_slab_rule_resolves_screened_radial_scale():
    """Strong screening agrees with independent polar integration, not a Duffy clone."""
    import jax
    from vcoul import get_kernel, slab_minibz_photon_cubature, slab_minibz_graded_photon_cubature
    from vcoul.minibz import minibz_coulomb_moment
    jax.config.update('jax_enable_x64', True)
    geometry = _hexagonal_cell()
    kernel, grid = get_kernel(2), (3, 3, 1)
    certificates = []
    bare, screened = kernel.q0_average(geometry, grid,
        S_cart=np.diag([-1., -1., 0.]), certificate_fn=certificates.append)
    np.testing.assert_allclose(np.asarray(bare), _polar_reference(geometry, 0.), rtol=2e-12)
    np.testing.assert_allclose(np.asarray(screened), _polar_reference(geometry, 1.), rtol=2e-12)
    assert certificates[0].final_error_ratio <= 1.

    receipt = slab_minibz_photon_cubature(kernel, geometry, grid)
    direct = slab_minibz_graded_photon_cubature(kernel, geometry, grid)
    assert receipt.orders == direct.orders
    for actual, other in zip(receipt.chunks, direct.chunks):
        np.testing.assert_array_equal(actual.q_cart, other.q_cart)
        np.testing.assert_array_equal(actual.sample_weight, other.sample_weight)
        np.testing.assert_array_equal(actual.D_raw, other.D_raw)
    chunk = receipt.chunks[-1]
    n = chunk.physical_count
    weight, q, v = chunk.sample_weight[:n], chunk.q_cart[:n], chunk.D_raw[:n, 0, 0]
    tt = np.einsum('q,qab->ab', weight, -chunk.D_raw[:n, 1:, 1:])/sum(weight)
    np.testing.assert_allclose(kernel.q0_average_transverse_tensor(geometry, grid), tt, rtol=1e-14)
    moment = np.einsum('q,qa,qb->ab', weight*v, q, q)/sum(weight*v)
    np.testing.assert_allclose(minibz_coulomb_moment(geometry.bvec, grid, is_2d=True),
                               moment, rtol=1e-14, atol=1e-16)


@pytest.mark.parametrize('bare_bad', [True, False])
def test_slab_certificate_refuses_either_unconverged_final_average(bare_bad):
    """A constant screened value cannot hide a divergent bare final pair, or vice versa."""
    from vcoul.slab_2d import Slab2D
    receipt = SimpleNamespace(orders=(16, 24, 32), physical_counts=(1, 1, 1),
                              polygon_vertices=np.zeros((6, 2)))
    final = (32, 1.1 if bare_bad else 1., 2. if bare_bad else 2.1)
    with pytest.raises(ValueError, match='slab_q0_polygon_not_converged'):
        Slab2D._require_q0_ladder_converged(receipt, [(16, 1., 2.), (24, 1., 2.), final])


def test_shared_slab_rule_resolves_actual_near_real_head_derivative():
    """The old radial pair misses a physical slope; the shared rule matches polar quadrature."""
    import json
    from pathlib import Path
    from scipy.integrate import quad
    from vcoul import CoulombGeometry,get_kernel,scalar_resolvent_head
    from vcoul.minibz import (_slab_minibz_wigner_seitz_polygon,
                             _slab_minibz_graded_rule,_photon_D_raw)
    from vcoul.resolvent_head import _chunk_fields
    from vcoul.slab_2d import _Q0_LADDER_ATOL as atol,_Q0_LADDER_RTOL as rtol
    def decode(v):
        if isinstance(v,dict):
            return complex(v['real'],v['imag']) if set(v)=={'real','imag'} else {k:decode(x) for k,x in v.items()}
        return [decode(x) for x in v] if isinstance(v,list) else v
    row=decode(json.loads((Path(__file__).parents[1]/'data/slab_head_response_actions.json').read_text()))
    geometry=CoulombGeometry(np.asarray(row['geometry']['bvec']),row['geometry']['cell_volume'])
    response={k:({n:np.asarray(a) for n,a in value.items()} if k=='moments' else np.asarray(value))
              for k,value in row['response'].items()}
    kernel,grid=get_kernel(2),tuple(row['kgrid'])
    polygon,_,area=_slab_minibz_wigner_seitz_polygon(geometry.bvec,grid)
    old=[]
    for order in (12,16):
        q,weights,*_=_slab_minibz_graded_rule(polygon,area,order)
        bare,_=_photon_D_raw(q,kind='slab',zc=kernel.truncation_half_height(geometry))
        fields=_chunk_fields(q,bare[:,0,0],weights,response)
        old.append(fields['dWc_ds'][0]/weights.sum())
    old_ratio=abs(old[1]-old[0])/(atol+rtol*max(map(abs,old)))
    assert old_ratio>1.5  # Actual original failure1.964, without altering its tolerance.
    fields=scalar_resolvent_head(kernel,geometry,grid,response)
    assert fields['quadrature']['orders']==[16,24,32]

    # Independent polar integration over the exact Bragg-plane sectors:
    # no provider polygon, Duffy map, Gauss nodes or _chunk_fields here.
    # This actual cell is slightly strained; assuming a regular hexagon
    # would itself introduce a relative domain error of about6e-10.
    b0,b1=geometry.bvec[:2,:2]/np.asarray(grid[:2])[:,None]
    planes=np.array([b0,b1,b1-b0,-b0,-b1,b0-b1])
    planes=planes[np.argsort(np.arctan2(planes[:,1],planes[:,0]))]
    offsets=np.sum(planes**2,axis=1)/2
    vertices=np.array([np.linalg.solve(planes[[i,(i+1)%6]],offsets[[i,(i+1)%6]]) for i in range(6)])
    assert np.all(vertices@planes.T<=offsets+1e-14)
    polar_area=.5*abs(np.sum(vertices[:,0]*np.roll(vertices[:,1],-1)-vertices[:,1]*np.roll(vertices[:,0],-1)))
    breaks=np.r_[0.,np.sort(np.mod(np.arctan2(vertices[:,1],vertices[:,0]),2*np.pi)),2*np.pi]
    zc=kernel.truncation_half_height(geometry)
    xi,dxi=response['Xi'][0],response['dXi_ds'][0]
    def integrate(derivative):
        def angle(phi):
            u=np.array([np.cos(phi),np.sin(phi),0.])
            projection=planes@u[:2]
            radius=min(h/d for h,d in zip(offsets,projection) if d>0)
            s=u@xi@u;ds=u@dxi@u
            def radial(r):
                if r==0:return 0j
                bare=8*np.pi*(-np.expm1(-zc*r))/r**2
                denominator=1-bare*r*r*s
                return r*bare*bare*r*r*(ds/denominator**2 if derivative else s/denominator)
            return complex(quad(lambda r:radial(r).real,0,radius,epsabs=1e-10,epsrel=1e-12)[0],
                           quad(lambda r:radial(r).imag,0,radius,epsabs=1e-10,epsrel=1e-12)[0])
        total=0j
        for lo,hi in zip(breaks[:-1],breaks[1:]):
            total+=complex(quad(lambda t:angle(t).real,lo,hi,epsabs=1e-9,epsrel=1e-11)[0],
                           quad(lambda t:angle(t).imag,lo,hi,epsabs=1e-9,epsrel=1e-11)[0])
        return total/polar_area
    for key,derivative in [('Wc',False),('dWc_ds',True)]:
        np.testing.assert_allclose(fields[key][0],integrate(derivative),rtol=2e-11,atol=1e-9)


# ==========================================================================
# Source: tests/test_srlr_aniso_fit_cpu.py
# ==========================================================================
import numpy as np
import pytest

from gw import lr_channels as LC


def _ws_q(bvec, ngrid, dim):
    f = np.stack(np.meshgrid(*[np.arange(n) / n for n in ngrid], indexing="ij"),
                 -1).reshape(-1, 3)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1)
                       for k in ((-1, 0, 1) if dim == 3 else (0,))])
    cand = (f[:, None, :] + shifts[None]) @ bvec
    q = cand[np.arange(len(f)), np.argmin(np.linalg.norm(cand, axis=2), axis=1)]
    if dim == 2:
        q[:, 2] = 0.0
    return q


def _synth_P(q, S, n_L, c0, *, radial):
    rng = np.random.default_rng(7)
    dim = S.shape[0]
    L = np.linalg.cholesky(-S)
    f = 0.4 * rng.standard_normal((dim, dim))
    g = rng.standard_normal((dim, n_L)) + 1j * rng.standard_normal((dim, n_L))
    h = rng.standard_normal((dim, n_L, dim)) + 1j * rng.standard_normal((dim, n_L, dim))
    qk = q[:, :dim]
    q2 = np.sum(qk * qk, axis=1)
    lead = np.arange(n_L) == c0
    P = np.zeros((len(q), n_L, n_L), complex)
    for k in range(dim):
        if radial:
            u = (qk @ L[:, k] * (1 + 0.3 * q2 - 0.2 * q2 ** 2))[:, None] \
                * np.where(lead, 1.0, 0.4 * g[0])[None]
            V = np.where(lead, 0.0, 0.3 * g[k])[None] * (1 + 0.5 * q2)[:, None]
            P -= V[:, :, None] * np.conj(V[:, None, :])
        else:
            u = 0.3 * g[k][None] * (1 + 0.5 * q2)[:, None] + 0.3j * np.einsum("ad,nd->na", h[k], qk)
            u[:, c0] = (qk @ L[:, k]) * (1 + 0.3 * q2 + (qk @ f[k]) ** 2)
        P -= u[:, :, None] * np.conj(u[:, None, :])
    return P


def _fit(bvec, ngrid, fine, S, n_L, c0, *, radial=False, S_anchor=None):
    dim = S.shape[0]
    qc = _ws_q(bvec, ngrid, dim)
    r_fit = 0.9 * 0.5 * min(np.linalg.norm(bvec[i]) for i in range(dim))
    S3 = np.zeros((3, 3))
    S3[:dim, :dim] = S if S_anchor is None else S_anchor
    Ft = np.ones((len(qc), n_L, 2), complex)
    model, info = LC.fit_model(qc, Ft, _synth_P(qc, S, n_L, c0, radial=radial),
                               r_mu=np.zeros((2, 3)), S_cart=S3, c0=c0,
                               sys_dim=dim, r_fit=r_fit)
    qf = _ws_q(bvec, fine, dim)
    qn = np.linalg.norm(qf, axis=1)
    qf = qf[(qn > 1e-9) & (qn < r_fit / 3)]
    Pt = _synth_P(qf, S, n_L, c0, radial=radial)
    Pm = LC.model_P(model, qf)
    head = lambda P: P[:, c0, c0].real / np.sum(qf[:, :dim] ** 2, 1)   # noqa: E731
    return info, qf, np.linalg.norm(Pm - Pt) / np.linalg.norm(Pt), \
        np.max(np.abs(head(Pm) - head(Pt))) / np.max(np.abs(head(Pt)))


S_BULK = np.array([[-0.30, 0.03, 0.0], [0.03, -0.18, 0.01], [0.0, 0.01, -0.06]])
B_ORTHO = np.diag(2 * np.pi / np.array([5.0, 6.5, 9.0]))
S_SLAB = np.array([[-0.25, 0.02], [0.02, -0.12]])
B_RECT = np.diag([2 * np.pi / 6.2, 2 * np.pi / 8.4, 2 * np.pi / 30.0])


@pytest.mark.parametrize("anchor", ["S", "mean"])
def test_bulk_head_is_q_S_q(anchor):
    # The radial fit this replaced gave S̄ = −0.18 in every direction (head
    # error 34 % near Γ); the direction-resolved fit returns the tensor even
    # when anchored to S̄·1, because the anchor is soft.
    S_anchor = None if anchor == "S" else np.eye(3) * np.trace(S_BULK) / 3
    info, _, err_P, err_head = _fit(B_ORTHO, (6, 6, 6), (11, 11, 11), S_BULK, 1, 0,
                                    S_anchor=S_anchor)
    assert np.linalg.norm(info["S_fit"] - S_BULK) / np.linalg.norm(S_BULK) < 0.03
    assert err_head < 0.03 and err_P < 0.03


def test_slab_head_wings_and_gz_block():
    info, _, err_P, err_head = _fit(B_RECT, (9, 9, 1), (15, 15, 1), S_SLAB, 5, 2)
    assert np.allclose(info["S_fit"], S_SLAB, atol=1e-4)
    assert err_P < 1e-4 and err_head < 1e-4


@pytest.mark.parametrize("case", ["bulk_cubic", "slab_hex"])
def test_radial_P_stays_radial(case):
    if case == "bulk_cubic":
        args = (np.eye(3) * 2 * np.pi / 6.0, (6, 6, 6), (11, 11, 11), -0.2 * np.eye(3), 1, 0)
    else:
        a = 6.0
        b = 2 * np.pi / a * np.array([[1, -1 / np.sqrt(3), 0], [0, 2 / np.sqrt(3), 0],
                                      [0, 0, a / 30.0]])
        args = (b, (9, 9, 1), (12, 12, 1), -0.24 * np.eye(2), 7, 3)
    info, _, err_P, err_head = _fit(*args, radial=True)
    S = args[3]
    assert np.allclose(info["S_fit"], S, atol=1e-5)
    assert err_P < 1e-5 and err_head < 1e-5
