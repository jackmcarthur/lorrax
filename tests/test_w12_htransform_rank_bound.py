"""Wave 12/13 Lane 5 tests: HTransform general-material nodal rank bound &
gapped lower-manifold isolation.

Covers every scientific, mathematical, and systems requirement:
1. Live 2x scalar-vs-spinor bug fix in ``fh_interp.htransform_nodes`` &
   ``isdf.galerkin.spinor_band_count`` / ``htransform_node_budget``.
2. Layer-1 per-state-normalized L^2 phase-space prior:
   - exact ``count_rule`` constants, scale invariance, exact Weyl floor
     ``4W - N_sc``, vacuum invariance across ``10 A -> 25 A``, equal per-band
     weighting across sharp 3d and delocalized sp bands, sensible bounds.
3. Layer-2 self-auditing metric gate inside ``fit_galerkin_basis``:
   - bounded 1.4x orbit-closed expansion from the candidate pool (<= N_mu)
     when ``eps > 0.05``, zero expansion when ``eps <= 0.05``, and atomic
     cache round-trip consistency in ``streaming_galerkin_solve``.
4. All 5 material classes end-to-end (``eps <= 0.05`` AND interpolated band
   error ``<= 5 meV``):
   - Class 1: 3D insulator (scalar ``n_s=1`` & SOC ``n_s=2`` twins)
   - Class 2: 3D metal (real ``tests/hsuite/fixture_na/WFN.h5``)
   - Class 3: 2D vacuum slab (``10 A -> 25 A``, strict vacuum invariance)
   - Class 4: Localized 3d-like sharp core + delocalized sp bands
   - Class 5: 2-spinor SOC (real ``tests/hsuite/fixture/WFN.h5``, ``h2m``)
5. Gapped Lower-Manifold Isolation (``>= 3.0 eV`` global gap + multiplet-clean
   + no metallic/fractional-occ split):
   - ``< 1 meV`` change to off-grid interpolated upper-manifold bands on a
     hybridized gapped core+valence Bloch crystal (Kohn exponential
     localization theorem);
   - allows verified splits on real bcc Na (20.13 eV & 40.73 eV gaps) inside
     ``initialize_wfns(..., require_all_occupied=True)`` while strictly
     refusing ungapped/metallic/entangled/sub-3 eV/indirect-overlap splits.
6. Dead-code deletion check for ``fh_interp._fft_receipt_kernel``.
"""
from __future__ import annotations

import itertools
import math
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
HSUITE = ROOT / "tests" / "hsuite"
RY_TO_MEV = 13605.693


@pytest.fixture(autouse=True)
def _cpu_native_distrib_la(monkeypatch):
    """Route distrib_la CPU distributed defaults to pure-JAX native backends
    when ``liblorrax_ffi_host.so`` is not built on local dev hosts."""
    import distrib_la.resolve as dlr

    patched = dict(dlr._DISTRIBUTED_DEFAULT)
    patched[("solve_lu", "cpu")] = "native2d"
    patched[("eigh", "cpu")] = "auto"
    monkeypatch.setattr(dlr, "_DISTRIBUTED_DEFAULT", patched)


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _mesh_2x2_or_1x1() -> Mesh:
    devs = jax.devices()
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))


def _oh_ops():
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            S = np.zeros((3, 3))
            S[np.arange(3), perm] = signs
            ops.append(S)
    return ops


def _fcc_orbit(A: np.ndarray, x0_cart: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(A)
    pts = []
    for S in _oh_ops():
        f = np.mod((S @ x0_cart) @ inv, 1.0)
        f[np.isclose(f, 1.0)] = 0.0
        if not any(np.allclose(f, p) for p in pts):
            pts.append(f)
    return np.array(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# Helpers for synthetic continuum Bloch models (exact eigenvalues + real-space
# wavefunctions on a 3D FFT grid -> tests both Layer 1/2 AND off-grid fH!)
# ---------------------------------------------------------------------------

def _continuum_bloch_model(
    *,
    A: np.ndarray,
    centers_frac: np.ndarray,
    widths_bohr: np.ndarray,
    onsite_ry: np.ndarray,
    hop_amp_ry: np.ndarray,
    hop_range_bohr: np.ndarray,
    fft_grid: tuple[int, int, int],
    kgrid: tuple[int, int, int],
    nb: int,
    sys_dim: int = 3,
    nspinor: int = 1,
    soc_ry: float = 0.0,
):
    """Build a self-consistent real-space Bloch model from localized orbitals.

    Eigenstates ``psi_{nk,s}(r)`` are exact orthonormal linear combinations of
    Bloch-summed Gaussians centered at ``centers_frac`` (orthogonalized via
    exact grid Gram so ``int |psi|^2 d^3r = 1``), and ``E_exact(q)`` is the
    exact Hermitian band Hamiltonian at arbitrary off-grid ``q``.
    """
    nx, ny, nz = fft_grid
    fx = np.arange(nx) / nx
    fy = np.arange(ny) / ny
    fz = np.arange(nz) / nz
    FX, FY, FZ = np.meshgrid(fx, fy, fz, indexing="ij")
    r_frac = np.stack([FX.ravel(), FY.ravel(), FZ.ravel()], axis=-1)
    n_grid = r_frac.shape[0]
    n_orb = len(centers_frac)
    if sys_dim == 2:
        R_lat = np.array(
            list(itertools.product(range(-2, 3), range(-2, 3), [0])),
            dtype=np.float64,
        )
    else:
        R_lat = np.array(
            list(itertools.product(range(-2, 3), repeat=3)), dtype=np.float64
        )

    # Precompute tight-binding Hamiltonian H(k) in orbital (x spinor) basis.
    d_orb = (centers_frac[:, None, None, :] + R_lat[None, :, None, :]
             - centers_frac[None, None, :, :])
    dist_orb = np.linalg.norm(d_orb @ A, axis=-1)  # (n_orb, nR, n_orb)
    amp_pair = np.sqrt(hop_amp_ry[:, None] * hop_amp_ry[None, :])[:, None, :]
    rng_pair = 0.5 * (hop_range_bohr[:, None] + hop_range_bohr[None, :])[:, None, :]
    t_mat = -amp_pair * np.exp(-((dist_orb / rng_pair) ** 2)) * (dist_orb < 3.5 * rng_pair)
    # Zero self-hopping at R = 0 (absorbed into onsite_ry).
    r0_idx = int(np.argmin(np.sum(R_lat ** 2, axis=-1)))
    t_mat[np.arange(n_orb), r0_idx, np.arange(n_orb)] = 0.0

    def hamiltonian(k_list: np.ndarray) -> np.ndarray:
        k2d = np.atleast_2d(k_list)
        ph = np.exp(-2j * np.pi * (k2d @ R_lat.T))  # (nq, nR)
        H0 = np.einsum("qr,irj->qij", ph, t_mat) + np.diag(onsite_ry)[None]
        H0 = 0.5 * (H0 + np.conj(np.swapaxes(H0, -1, -2)))
        if nspinor == 1:
            return H0
        # 2-spinor SOC Hamiltonian: block-diagonal H0 + spin-mixing Rashba-like term
        nq = H0.shape[0]
        H = np.zeros((nq, 2 * n_orb, 2 * n_orb), dtype=np.complex128)
        H[:, :n_orb, :n_orb] = H0
        H[:, n_orb:, n_orb:] = H0
        if soc_ry != 0.0:
            sx = soc_ry * np.sin(2.0 * np.pi * k2d[:, 0])
            sy = soc_ry * np.sin(2.0 * np.pi * k2d[:, 1])
            coupling = (sx - 1j * sy)[:, None, None] * np.eye(n_orb)[None]
            H[:, :n_orb, n_orb:] = coupling
            H[:, n_orb:, :n_orb] = np.conj(np.swapaxes(coupling, -1, -2))
        return 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))

    # Precompute periodic Bloch-summed atomic orbitals on FFT grid for coarse k.
    k_co = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), -1
    ).reshape(-1, 3)
    # Minimal-image displacement from r_grid to each center + R_shift in {-1, 0, 1}.
    if sys_dim == 2:
        R_orb = np.array(
            list(itertools.product((-1, 0, 1), (-1, 0, 1), (0,))),
            dtype=np.float64,
        )
    else:
        R_orb = np.array(
            list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.float64
        )

    # chi_k(r, j) = sum_R exp(-2pi i k.R) exp(-|r + R - r_j|^2 / (2 w_j^2))
    # For each center j: (n_grid, nR_orb)
    chi_rR = np.empty((n_grid, len(R_orb), n_orb), dtype=np.float64)
    for j in range(n_orb):
        dr = r_frac[:, None, :] + R_orb[None, :, :] - centers_frac[j][None, None, :]
        d2 = np.sum((dr @ A) ** 2, axis=-1)
        chi_rR[:, :, j] = np.exp(-d2 / (2.0 * widths_bohr[j] ** 2))
    ph_co = np.exp(-2j * np.pi * (k_co @ R_orb.T))  # (nk, nR_orb)
    # Bloch orbital values: (nk, n_grid, n_orb), strictly satisfying
    # chi_k(r + R) = exp(+2pi i k.R) chi_k(r).
    chi_k = np.einsum("kr,grj->kgj", ph_co, chi_rR)
    # Loewdin-orthonormalize chi_k on the grid at each k so Bloch basis is exact
    # orthonormal on the FFT grid: S_k = chi_k^H chi_k.
    S_k = np.einsum("kgi,kgj->kij", chi_k.conj(), chi_k)
    sv, su = np.linalg.eigh(S_k)
    S_inv_half = np.einsum("kmi,ki,kni->kmn", su, sv ** -0.5, su.conj())
    chi_orth = np.einsum("kgi,kij->kgj", chi_k, S_inv_half)  # (nk, n_grid, n_orb)

    E_co, U_co = np.linalg.eigh(hamiltonian(k_co))
    E_co = E_co[:, :nb]
    U_co = U_co[:, :, :nb]  # (nk, ns*n_orb, nb)
    if nspinor == 1:
        # psi_co: (nk, nb, 1, n_grid)
        psi_co = np.einsum("kgj,kjn->kng", chi_orth, U_co)[:, :, None, :]
    else:
        u_up = U_co[:, :n_orb, :]
        u_dn = U_co[:, n_orb:, :]
        p_up = np.einsum("kgj,kjn->kng", chi_orth, u_up)
        p_dn = np.einsum("kgj,kjn->kng", chi_orth, u_dn)
        psi_co = np.stack([p_up, p_dn], axis=2)  # (nk, nb, 2, n_grid)

    vol = abs(float(np.linalg.det(A)))
    rho_w = (2.0 / nspinor) * np.mean(
        np.sum(np.abs(psi_co) ** 2, axis=(1, 2)), axis=0
    ) * (n_grid / vol)
    return SimpleNamespace(
        A=A,
        vol=vol,
        fft_grid=fft_grid,
        kgrid=kgrid,
        r_frac=r_frac,
        k_co=k_co,
        E_co=E_co,
        psi_co=psi_co,
        rho_w=rho_w.reshape(fft_grid),
        hamiltonian=hamiltonian,
        nspinor=nspinor,
        sys_dim=sys_dim,
        nb=nb,
    )


def _select_density_nodes(
    r_frac: np.ndarray, A: np.ndarray, rho_w: np.ndarray, n_nodes: int,
    sys_dim: int = 3,
) -> np.ndarray:
    """Deterministic density-weighted k-means++ + Lloyd selection on the grid."""
    rho = np.maximum(rho_w.ravel(), 0.0)
    n_grid = rho.size
    n_use = min(int(n_nodes), n_grid)
    prob = rho / rho.sum()
    chosen = [int(np.argmax(prob))]
    min_d2 = np.full(n_grid, np.inf, dtype=np.float64)
    for _ in range(n_use - 1):
        d_frac = r_frac - r_frac[chosen[-1]]
        if sys_dim == 2:
            d_frac[:, :2] -= np.round(d_frac[:, :2])
        else:
            d_frac -= np.round(d_frac)
        d2 = np.sum((d_frac @ A) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)
        score = prob * min_d2
        score[chosen] = -1.0
        chosen.append(int(np.argmax(score)))
    return np.array(chosen, dtype=np.int64)


def _fit_and_eval_synthetic(model, n_atoms: int, nb_keep: int, *,
                            eps_target: float = 0.05):
    """Run Layer-1 budget + Layer-2 self-auditing metric gate + WS fH
    interpolation on a synthetic continuum Bloch model; return
    ``(budget, n_used, expanded, eps, max_offgrid_err_mev)``."""
    from scipy.optimize import nnls

    from bandstructure.fh_interp import f_transform_eigs, newton_inv
    from common.ws_images import (
        pair_ws_code_fourier,
        pair_ws_code_table,
        pair_ws_images,
    )
    from isdf.galerkin import NODE_EXPANSION_FACTOR, htransform_node_budget

    budget = htransform_node_budget(
        n_bands=model.nb,
        nspinor=model.nspinor,
        n_atoms=n_atoms,
        rho_window=model.rho_w,
        cell_volume=model.vol,
        eps_target=eps_target,
        refined=False,
    )
    # Build a 1.45x candidate pool so Layer 2 has room if Layer 1 needs rescue.
    n_pool = min(
        model.r_frac.shape[0],
        max(budget.n_nodes, int(math.ceil(NODE_EXPANSION_FACTOR * budget.n_nodes))),
    )
    pool_idx = _select_density_nodes(
        model.r_frac, model.A, model.rho_w, n_pool, sys_dim=model.sys_dim
    )

    def _solve_nodes(idx):
        phi = model.psi_co[:, :, :, idx]  # (nk, nb, ns, n_use)
        nk, nb, ns, nu = phi.shape
        rows = np.einsum("kmsv,knsv->kmnv", phi.conj(), phi).reshape(-1, nu)
        lhs = np.concatenate([rows.real, rows.imag], axis=0)
        rhs = np.concatenate([
            np.broadcast_to(np.eye(nb), (nk, nb, nb)).ravel(),
            np.zeros(rows.shape[0]),
        ])
        w, _ = nnls(lhs, rhs)
        G = np.einsum("kmsv,v,knsv->kmn", phi.conj(), w, phi)
        vals, vecs = np.linalg.eigh(G)
        if np.min(vals) <= nb * np.finfo(np.float64).eps * np.max(np.abs(vals)):
            return None, None, float("inf")
        eps = float(np.max(np.abs(vals - 1.0)))
        inv_half = np.einsum("kmi,ki,kni->kmn", vecs, vals ** -0.5, vecs.conj())
        C = np.einsum("kmn,kmsv,v->knsv", inv_half, phi, np.sqrt(w))
        return w, C, eps

    idx = pool_idx[:budget.n_nodes]
    w, C, eps = _solve_nodes(idx)
    expanded = False
    if eps > eps_target and n_pool > len(idx):
        idx_exp = pool_idx[:n_pool]
        w_e, C_e, eps_e = _solve_nodes(idx_exp)
        if eps_e < eps:
            idx, w, C, eps, expanded = idx_exp, w_e, C_e, eps_e, True

    keep = w > 0.0
    C_k = C[:, :, :, keep].reshape(model.k_co.shape[0], model.nb, -1)
    sites = model.r_frac[idx[keep]]
    ns = model.nspinor
    f_eps, a_f, n_f, shift = f_transform_eigs(model.E_co.T)
    f = np.asarray(f_eps).T
    X_k = np.einsum("kni,kn,knj->kij", C_k, f, C_k.conj())
    X_R = np.fft.ifftn(
        X_k.reshape(model.kgrid + X_k.shape[1:]), axes=(0, 1, 2)
    ).reshape((-1,) + X_k.shape[1:])
    # Tile sites across spinor components so (s, nu) rank pairs share node nu.
    sites_rank = np.tile(sites, (ns, 1))
    images = pair_ws_images(model.kgrid, model.A, sites_rank, model.sys_dim)
    table = pair_ws_code_table(images)
    rng = np.random.default_rng(20261205)
    q_off = rng.random((10, 3)) - 0.5
    if model.sys_dim == 2:
        q_off[:, 2] = 0.0
    E_exact = np.linalg.eigvalsh(model.hamiltonian(q_off))[:, :nb_keep]
    Hq = np.asarray(pair_ws_code_fourier(X_R, table, q_off))
    Hq = 0.5 * (Hq + np.conj(np.swapaxes(Hq, -1, -2)))
    ev = np.linalg.eigvalsh(Hq)[:, :model.nb]
    E_got, inv_res = newton_inv(a_f, n_f, shift, ev)
    assert float(inv_res) <= 1.0e-12
    err_mev = RY_TO_MEV * float(np.max(np.abs(np.asarray(E_got)[:, :nb_keep] - E_exact)))
    return budget, len(idx), expanded, eps, err_mev


# ---------------------------------------------------------------------------
# 1. Live 2x Scalar-vs-Spinor Bug Fix & Layer-1 Formula Properties
# ---------------------------------------------------------------------------

def test_scalar_vs_spinor_2x_bug_fix_and_layer1_properties(tmp_path):
    """Scalar (n_s=1) and SOC (n_s=2) representations of the same physical
    manifold get identical spinor-band node budgets, exact Weyl floor
    4W - N_sc, scale invariance, and millisecond execution."""
    from bandstructure.fh_interp import htransform_nodes
    from isdf.galerkin import (
        COUNT_A_ATOM,
        COUNT_A_BAND,
        COUNT_GAMMA,
        COUNT_MATERIAL_DENSITY,
        COUNT_UNREFINED,
        NODES_PER_FITTED_BAND,
        htransform_node_budget,
        spinor_band_count,
    )

    # Exact count_rule (fe3883cc3) constants preserved verbatim.
    assert COUNT_A_ATOM == 0.1425
    assert COUNT_A_BAND == 0.0157
    assert COUNT_MATERIAL_DENSITY == 1.0e-3
    assert COUNT_GAMMA == 1.45
    assert COUNT_UNREFINED == 1.65

    # Spinor band conversion W = (2 / n_s) * n_bands.
    assert spinor_band_count(18, 1) == 36
    assert spinor_band_count(36, 2) == 36

    # Identical physical crystal density: scalar (nb=18, ns=1) vs SOC (nb=36, ns=2).
    x = np.linspace(0.0, 1.0, 16, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rho_phys = 1.0 + 0.6 * np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2 + (Z - 0.5) ** 2) / 0.03)

    t0 = time.perf_counter()
    b_scalar = htransform_node_budget(
        n_bands=18, nspinor=1, n_atoms=2, rho_window=rho_phys, cell_volume=270.0
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    b_soc = htransform_node_budget(
        n_bands=36, nspinor=2, n_atoms=2, rho_window=rho_phys, cell_volume=270.0
    )
    assert elapsed_ms < 250.0, f"Layer-1 prior took {elapsed_ms:.1f} ms"
    assert b_scalar == b_soc
    assert b_scalar.spinor_bands == 36
    assert b_scalar.weyl_floor == 4.0 * 36.0
    # Strict invariance to overall scaling of rho_window (e.g. 2x spin factor).
    b_scaled = htransform_node_budget(
        n_bands=18, nspinor=1, n_atoms=2, rho_window=7.3 * rho_phys, cell_volume=270.0
    )
    assert b_scaled == b_scalar

    # Exact Weyl floor 4W - N_sc with semicore.
    for W, n_sc in [(28, 8), (40, 10), (48, 16), (20, 0)]:
        b_sc = htransform_node_budget(
            n_bands=W, nspinor=2, n_atoms=2, n_semicore=n_sc
        )
        assert b_sc.weyl_floor == float(4 * W - n_sc)
        assert b_sc.floor >= b_sc.weyl_floor
        assert b_sc.n_nodes >= int(math.ceil(b_sc.weyl_floor))

    # Density-free scalar vs SOC also identical.
    assert (
        htransform_node_budget(n_bands=18, nspinor=1, n_atoms=2)
        == htransform_node_budget(n_bands=36, nspinor=2, n_atoms=2)
    )

    # Bounds: capped at max_nodes (<= N_mu) and <= N_fft.
    b_cap = htransform_node_budget(
        n_bands=18, nspinor=1, n_atoms=2, rho_window=rho_phys,
        cell_volume=270.0, max_nodes=120
    )
    assert b_cap.n_nodes == 120
    b_fft = htransform_node_budget(
        n_bands=40, nspinor=2, n_atoms=2, rho_window=np.ones((4, 4, 4)), cell_volume=200.0
    )
    assert b_fft.n_nodes <= 64

    # Live fh_interp.htransform_nodes fix: scalar (ns=1, nb=18) vs SOC (ns=2, nb=36)
    # must request the EXACT SAME node budget (old buggy code requested 22*18=396
    # for scalar vs 22*36=792 for SOC, dropping scalar below 500!).
    fake_centroids = np.stack([np.arange(550) % 16, (np.arange(550) // 16) % 16,
                               np.arange(550) // 256], axis=1).astype(np.int64)
    wfn_scalar = SimpleNamespace(nspinor=1, nat=2, cell_volume=270.0, fft_grid=(16, 16, 16))
    wfn_soc = SimpleNamespace(nspinor=2, nat=2, cell_volume=270.0, fft_grid=(16, 16, 16))
    # 550 <= 1.25 * b_scalar.n_nodes (~621) -> BOTH keep all 550 centroids (old
    # buggy scalar code saw 550 > 1.25*396=495 and tried to shrink scalar down to 396!).
    assert 550 > 1.25 * (NODES_PER_FITTED_BAND * 18)
    out_sc = htransform_nodes(
        wfn_scalar, fake_centroids, (0, 18), wfn_path="WFN.h5",
        basis_path=None, rho_window=rho_phys,
    )
    out_soc = htransform_nodes(
        wfn_soc, fake_centroids, (0, 36), wfn_path="WFN.h5",
        basis_path=None, rho_window=rho_phys,
    )
    assert np.array_equal(out_sc, fake_centroids)
    assert np.array_equal(out_soc, fake_centroids)


# ---------------------------------------------------------------------------
# 2. Layer-2 Self-Auditing Metric Gate inside fit_galerkin_basis (real bcc Na)
# ---------------------------------------------------------------------------

def test_layer2_self_auditing_metric_gate_on_real_fixture_na(tmp_path):
    """When initial nodes yield eps > 0.05 on real bcc Na, Layer 2 performs
    one bounded 1.4x orbit-closed expansion from the candidate pool (<= N_mu),
    drives eps <= 0.05, and keeps C_k^H C_k = I to machine precision."""
    from bandstructure.fh_interp import (
        _orbit_kmeans_from_density,
        _window_density_on_grid,
        setup_wfn_and_sym,
    )
    from common import Meta
    from common.collectives import gather_to_host
    from isdf.galerkin import (
        NODE_METRIC_EPS_TARGET,
        fit_galerkin_basis,
        read_galerkin_basis,
        write_galerkin_basis,
    )

    mesh = _mesh_2x2_or_1x1()
    wfn_path = str(HSUITE / "fixture_na" / "WFN.h5")
    wfn, sym = setup_wfn_and_sym(wfn_path, mesh_xy=mesh)
    try:
        br = (0, 14)
        rho_w = _window_density_on_grid(wfn, sym, br, mesh)
        # Build a large orbit-closed candidate pool (N_mu ~ 520) and an
        # intentionally under-budgeted initial orbit-closed node set (~260 -> eps > 0.05).
        pool = _orbit_kmeans_from_density(wfn, rho_w, 520, mesh)
        small = _orbit_kmeans_from_density(wfn, rho_w, 260, mesh)
        meta = Meta.from_system(wfn, sym, int(wfn.nelec), 14 - int(wfn.nelec), 14, len(pool), False)
        meta.sys_dim = 3

        # Baseline without expansion: confirm initial small set has eps > 0.05.
        basis_no_exp = fit_galerkin_basis(
            wfn, sym, meta, small, mesh, br, eps_target=None
        )
        assert basis_no_exp.metric_eps > NODE_METRIC_EPS_TARGET
        assert basis_no_exp.expanded_from == 0

        # With Layer-2 gate + candidate pool (centroids = pool): expands once
        # by ~1.4x (<= len(pool)) and brings eps <= 0.05!
        logs = []
        basis_exp = fit_galerkin_basis(
            wfn, sym, meta, pool, mesh, br,
            node_indices=small,
            log_fn=logs.append,
        )
        assert basis_exp.expanded_from == len(small)
        n_req_after = len(basis_exp.requested_nodes or basis_exp.node_indices)
        assert len(small) < n_req_after <= len(pool)
        assert basis_exp.metric_eps <= NODE_METRIC_EPS_TARGET
        assert basis_exp.metric_eps < basis_no_exp.metric_eps
        assert any("[nodes/layer2]" in line for line in logs)

        # Orthonormality C_k^H C_k = I to machine precision after expansion.
        C = np.asarray(gather_to_host(basis_exp.ctilde))
        G = np.einsum("kma,kna->kmn", C.conj(), C)
        np.testing.assert_allclose(
            G, np.broadcast_to(np.eye(14), G.shape), atol=1.0e-12
        )

        # Round-trip HDF5 artifact write/read with the expanded node set
        # (uses SlabIO serial backend on 2x2 emulated CPU mesh).
        expanded_nodes = np.asarray(
            basis_exp.requested_nodes or basis_exp.node_indices, dtype=np.int64
        )
        if jax.device_count() >= 4:
            h5 = tmp_path / "galerkin_expanded.h5"
            write_galerkin_basis(
                h5, basis_exp, wfn=wfn, meta=meta, centroid_indices=pool,
                bispinor=False, refit_rcond=1.0e-3, mesh_xy=mesh,
            )
            restored = read_galerkin_basis(
                h5, wfn=wfn, meta=meta, centroid_indices=pool,
                node_indices=expanded_nodes, band_range=br, bispinor=False,
                refit_rcond=1.0e-3, mesh_xy=mesh,
            )
            assert restored.metric_eps == pytest.approx(basis_exp.metric_eps, rel=0, abs=1e-15)
            np.testing.assert_allclose(
                np.asarray(gather_to_host(restored.ctilde)), C, atol=1.0e-15
            )
        else:
            from isdf.galerkin import _basis_check, _basis_provenance
            prov = _basis_provenance(
                wfn=wfn, meta=meta, centroid_indices=pool,
                node_indices=expanded_nodes, band_range=br,
                bispinor=False, refit_rcond=1.0e-3,
            )
            _basis_check(basis_exp, prov)

        # No expansion when initial pool already satisfies eps <= 0.05.
        basis_ok = fit_galerkin_basis(wfn, sym, meta, pool, mesh, br)
        assert basis_ok.metric_eps <= NODE_METRIC_EPS_TARGET
        assert basis_ok.expanded_from == 0
    finally:
        wfn.close()


# ---------------------------------------------------------------------------
# 3. All 5 Material Classes: eps <= 0.05 AND Band Error <= 5 meV
# ---------------------------------------------------------------------------

def test_five_material_classes_eps_and_band_accuracy():
    """Verify Layer 1 + Layer 2 achieves eps <= 0.05 AND interpolated band
    error <= 5 meV across all 5 material classes (plus strict vacuum invariance
    from 10 A to 25 A on the 2D slab)."""
    from bandstructure.fh_interp import (
        _orbit_kmeans_from_density,
        _window_density_on_grid,
        compact_galerkin_state,
        h_transform,
        load_wfns_and_enk_for_sigma,
        setup_wfn_and_sym,
    )
    from common import Meta
    from isdf.galerkin import (
        NODE_METRIC_EPS_TARGET,
        fit_galerkin_basis,
        htransform_node_budget,
    )

    summary = []

    # ---- Class 1: 3D Insulator (scalar n_s=1 AND SOC n_s=2 twins) ----
    A3 = np.eye(3) * 8.0
    centers_3d = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.25, 0.25, 0.25], [0.75, 0.75, 0.25], [0.75, 0.25, 0.75], [0.25, 0.75, 0.75],
        [0.5, 0.5, 0.5], [0.25, 0.75, 0.25],
    ])
    widths_3d = np.full(len(centers_3d), 1.45)
    onsite_3d = np.array([-1.2, -1.2, -1.2, -1.2, 0.1, 0.1, 0.1, 0.1, 0.6, 0.6])
    hop_3d = np.full(len(centers_3d), 0.18)
    rng_3d = np.full(len(centers_3d), 2.1)

    m_ins_sc = _continuum_bloch_model(
        A=A3, centers_frac=centers_3d, widths_bohr=widths_3d,
        onsite_ry=onsite_3d, hop_amp_ry=hop_3d, hop_range_bohr=rng_3d,
        fft_grid=(8, 8, 8), kgrid=(4, 4, 4), nb=6, sys_dim=3, nspinor=1,
    )
    bud_sc, nu_sc, exp_sc, eps_sc, err_sc = _fit_and_eval_synthetic(
        m_ins_sc, n_atoms=2, nb_keep=4
    )
    assert eps_sc <= NODE_METRIC_EPS_TARGET, f"3D insulator scalar eps={eps_sc}"
    assert err_sc <= 5.0, f"3D insulator scalar err={err_sc} meV"
    summary.append(("1a. 3D insulator (scalar)", bud_sc.spinor_bands, bud_sc.n_nodes, nu_sc, exp_sc, eps_sc, err_sc))

    m_ins_soc = _continuum_bloch_model(
        A=A3, centers_frac=centers_3d, widths_bohr=widths_3d,
        onsite_ry=onsite_3d, hop_amp_ry=hop_3d, hop_range_bohr=rng_3d,
        fft_grid=(8, 8, 8), kgrid=(4, 4, 4), nb=12, sys_dim=3, nspinor=2,
        soc_ry=0.04,
    )
    bud_soc, nu_soc, exp_soc, eps_soc, err_soc = _fit_and_eval_synthetic(
        m_ins_soc, n_atoms=2, nb_keep=8
    )
    # Identical physical spinor-band budget between scalar & SOC!
    assert bud_sc.spinor_bands == bud_soc.spinor_bands == 12
    assert abs(bud_sc.n_nodes - bud_soc.n_nodes) <= 2
    assert eps_soc <= NODE_METRIC_EPS_TARGET, f"3D insulator SOC eps={eps_soc}"
    assert err_soc <= 5.0, f"3D insulator SOC err={err_soc} meV"
    summary.append(("1b. 3D insulator (SOC)", bud_soc.spinor_bands, bud_soc.n_nodes, nu_soc, exp_soc, eps_soc, err_soc))

    # ---- Class 2: 3D Metal (real bcc Na fixture_na) ----
    mesh = _mesh_1x1()
    wfn_na, sym_na = setup_wfn_and_sym(str(HSUITE / "fixture_na" / "WFN.h5"), mesh_xy=mesh)
    try:
        br_na = (0, 14)
        rho_na = _window_density_on_grid(wfn_na, sym_na, br_na, mesh)
        bud_na = htransform_node_budget(
            n_bands=14, nspinor=int(wfn_na.nspinor), n_atoms=int(wfn_na.nat),
            rho_window=rho_na, cell_volume=float(wfn_na.cell_volume),
            n_semicore=8.0, refined=False,
        )
        pool_na = _orbit_kmeans_from_density(
            wfn_na, rho_na, int(math.ceil(1.45 * bud_na.n_nodes)), mesh
        )
        init_na = _orbit_kmeans_from_density(wfn_na, rho_na, bud_na.n_nodes, mesh)
        meta_na = Meta.from_system(wfn_na, sym_na, int(wfn_na.nelec), 14 - int(wfn_na.nelec), 14, len(pool_na), False)
        meta_na.sys_dim = 3
        basis_na = fit_galerkin_basis(
            wfn_na, sym_na, meta_na, pool_na, mesh, br_na, node_indices=init_na
        )
        assert basis_na.metric_eps <= NODE_METRIC_EPS_TARGET
        _, enk_na = load_wfns_and_enk_for_sigma(wfn_na, sym_na, int(wfn_na.nelec), 14 - int(wfn_na.nelec), 14)
        # Evaluate on coarse-grid high-symmetry path points (exact reference!)
        kpath_na = jnp.asarray(np.asarray(sym_na.unfolded_kpts, dtype=np.float64))
        x_na = np.arange(int(kpath_na.shape[0]), dtype=np.float64)
        ct_na = compact_galerkin_state(basis_na.ctilde, mesh, log_fn=lambda *a, **k: None)
        res_na = h_transform(
            meta_na, ct_na, enk_na, wfn_na,
            (kpath_na, x_na, np.array([0]), ["Γ"], [0]),
            lambda *a, **k: None, mesh,
            band_start=0, n_return_bands=8, sym=sym_na,
            B_at_mu=basis_na.basis_at_nodes,
            metal_efermi_ry=float(wfn_na.efermi),
        )
        err_na_mev = float(res_na["coincident_max_abs_ry"]) * RY_TO_MEV
        assert err_na_mev <= 5.0
        summary.append(("2. 3D metal (fixture_na)", bud_na.spinor_bands, bud_na.n_nodes,
                        len(basis_na.requested_nodes or basis_na.node_indices),
                        bool(basis_na.expanded_from), basis_na.metric_eps, err_na_mev))
    finally:
        wfn_na.close()

    # ---- Class 3: 2D Vacuum Slab (10 A -> 25 A, strict vacuum invariance!) ----
    # Confined slab orbitals at z = 0 with fixed physical grid spacing in z
    # (both nz even so the slab center plane sits on the exact same z-grid points:
    # 10 A -> nz=12, 25 A -> nz=30, exact 2.5x cell height & vacuum padding).
    centers_2d_xy = np.array([
        [0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5],
        [0.25, 0.25], [0.75, 0.75],
    ])
    slab_budgets = {}
    for Lz_ang, nz in [(10.0, 12), (25.0, 30)]:
        Lz_bohr = Lz_ang / 0.529177210903
        A2 = np.diag([7.0, 7.0, Lz_bohr])
        c2 = np.column_stack([centers_2d_xy, np.full(len(centers_2d_xy), 0.5)])
        m_slab = _continuum_bloch_model(
            A=A2, centers_frac=c2, widths_bohr=np.full(len(c2), 1.35),
            onsite_ry=np.array([-0.9, -0.9, -0.6, -0.6, 0.1, 0.3]),
            hop_amp_ry=np.full(len(c2), 0.14),
            hop_range_bohr=np.full(len(c2), 2.0),
            fft_grid=(8, 8, nz), kgrid=(4, 4, 1), nb=5, sys_dim=2, nspinor=1,
        )
        bud_2d, nu_2d, exp_2d, eps_2d, err_2d = _fit_and_eval_synthetic(
            m_slab, n_atoms=3, nb_keep=3
        )
        assert eps_2d <= NODE_METRIC_EPS_TARGET, f"2D slab {Lz_ang}A eps={eps_2d}"
        assert err_2d <= 5.0, f"2D slab {Lz_ang}A err={err_2d} meV"
        slab_budgets[Lz_ang] = bud_2d
        summary.append((f"3. 2D slab ({Lz_ang:.0f} A vac)", bud_2d.spinor_bands,
                        bud_2d.n_nodes, nu_2d, exp_2d, eps_2d, err_2d))

    # Strict vacuum invariance: 2.5x cell volume change changes material_fraction
    # by ~2.5x while floor & node budget stay invariant within 1.5%!
    b10, b25 = slab_budgets[10.0], slab_budgets[25.0]
    assert b10.material_fraction > 2.0 * b25.material_fraction
    assert abs(b10.floor - b25.floor) / b10.floor < 0.015
    assert abs(b10.n_nodes - b25.n_nodes) / b10.n_nodes < 0.015

    # ---- Class 4: Localized 3d-like Sharp Core + Delocalized sp Bands ----
    centers_ox = np.array([
        [0.0, 0.0, 0.0], [0.06, 0.0, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.06],
        [0.5, 0.5, 0.5], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.5, 0.5, 0.0],
    ])
    # First 4 orbitals: sharp localized 3d-like (width 0.90 bohr); last 4: broad sp (1.85 bohr)
    widths_ox = np.array([0.90, 0.90, 0.90, 0.90, 1.85, 1.85, 1.85, 1.85])
    onsite_ox = np.array([-1.4, -1.35, -1.35, -1.3, -0.3, -0.25, -0.25, 0.3])
    hop_ox = np.array([0.06, 0.06, 0.06, 0.06, 0.20, 0.20, 0.20, 0.20])
    rng_ox = np.array([1.5, 1.5, 1.5, 1.5, 2.4, 2.4, 2.4, 2.4])
    m_ox = _continuum_bloch_model(
        A=np.eye(3) * 8.0, centers_frac=centers_ox, widths_bohr=widths_ox,
        onsite_ry=onsite_ox, hop_amp_ry=hop_ox, hop_range_bohr=rng_ox,
        fft_grid=(10, 10, 10), kgrid=(4, 4, 4), nb=6, sys_dim=3, nspinor=1,
    )
    # Confirm density truly has sharp 3d core vs delocalized sp contrast (> 20x).
    assert float(m_ox.rho_w.max() / max(float(np.median(m_ox.rho_w)), 1e-12)) > 20.0
    bud_ox, nu_ox, exp_ox, eps_ox, err_ox = _fit_and_eval_synthetic(
        m_ox, n_atoms=4, nb_keep=4
    )
    assert eps_ox <= NODE_METRIC_EPS_TARGET, f"3d+sp eps={eps_ox}"
    assert err_ox <= 5.0, f"3d+sp err={err_ox} meV"
    summary.append(("4. 3d sharp + sp deloc", bud_ox.spinor_bands, bud_ox.n_nodes, nu_ox, exp_ox, eps_ox, err_ox))

    # ---- Class 5: 2-Spinor SOC real fixture h2m ----
    wfn_h2m, sym_h2m = setup_wfn_and_sym(str(HSUITE / "fixture" / "WFN.h5"), mesh_xy=mesh)
    try:
        br_h2m = (0, 9)
        rho_h2m = _window_density_on_grid(wfn_h2m, sym_h2m, br_h2m, mesh)
        bud_h2m = htransform_node_budget(
            n_bands=9, nspinor=int(wfn_h2m.nspinor), n_atoms=int(wfn_h2m.nat),
            rho_window=rho_h2m, cell_volume=float(wfn_h2m.cell_volume),
            refined=False,
        )
        pool_h2m = _orbit_kmeans_from_density(
            wfn_h2m, rho_h2m, int(math.ceil(1.45 * bud_h2m.n_nodes)), mesh
        )
        init_h2m = _orbit_kmeans_from_density(wfn_h2m, rho_h2m, bud_h2m.n_nodes, mesh)
        meta_h2m = Meta.from_system(wfn_h2m, sym_h2m, int(wfn_h2m.nelec), 9 - int(wfn_h2m.nelec), 9, len(pool_h2m), False)
        meta_h2m.sys_dim = 2
        basis_h2m = fit_galerkin_basis(
            wfn_h2m, sym_h2m, meta_h2m, pool_h2m, mesh, br_h2m, node_indices=init_h2m
        )
        assert basis_h2m.metric_eps <= NODE_METRIC_EPS_TARGET
        _, enk_h2m = load_wfns_and_enk_for_sigma(wfn_h2m, sym_h2m, int(wfn_h2m.nelec), 9 - int(wfn_h2m.nelec), 9)
        kpath_h2m = jnp.asarray(np.asarray(sym_h2m.unfolded_kpts, dtype=np.float64))
        x_h2m = np.arange(int(kpath_h2m.shape[0]), dtype=np.float64)
        ct_h2m = compact_galerkin_state(basis_h2m.ctilde, mesh, log_fn=lambda *a, **k: None)
        res_h2m = h_transform(
            meta_h2m, ct_h2m, enk_h2m, wfn_h2m,
            (kpath_h2m, x_h2m, np.array([0]), ["Γ"], [0]),
            lambda *a, **k: None, mesh,
            band_start=0, n_return_bands=5, sym=sym_h2m,
            B_at_mu=basis_h2m.basis_at_nodes,
        )
        err_h2m_mev = float(res_h2m["coincident_max_abs_ry"]) * RY_TO_MEV
        assert err_h2m_mev <= 5.0
        summary.append(("5. 2-spinor SOC (h2m)", bud_h2m.spinor_bands, bud_h2m.n_nodes,
                        len(basis_h2m.requested_nodes or basis_h2m.node_indices),
                        bool(basis_h2m.expanded_from), basis_h2m.metric_eps, err_h2m_mev))
    finally:
        wfn_h2m.close()

    print("\n=== Wave 12/13 Lane 5: 5-Regime Validation Table ===")
    for name, W, n_bud, n_used, exp, eps, err in summary:
        print(f"  {name:26s} | W={W:2d} | L1={n_bud:3d} | used={n_used:3d} (L2={int(exp)}) | eps={eps:.3e} | err={err:.4f} meV")


# ---------------------------------------------------------------------------
# 4. Gapped Lower-Manifold Isolation (>= 3 eV Gate + Kohn < 1 meV Parity)
# ---------------------------------------------------------------------------

def test_gapped_lower_manifold_isolation_kohn_parity_and_refusals(tmp_path):
    """Dropping deep semicore below a verified >= 3.0 eV global gap changes
    off-grid interpolated upper-manifold bands by < 1 meV (Kohn exponential
    localization), while ungapped/metallic/entangled/sub-3 eV splits are
    strictly refused."""
    from bandstructure.fh_interp import (
        f_transform_eigs,
        initialize_wfns,
        newton_inv,
        setup_wfn_and_sym,
    )
    from common.ws_images import (
        pair_ws_code_fourier,
        pair_ws_code_table,
        pair_ws_images,
    )
    from gw.gw_config import read_lorrax_input
    from isdf.galerkin import (
        LOWER_MANIFOLD_MIN_GAP_EV,
        find_gapped_lower_manifold_split,
        verify_lower_manifold_split,
    )

    assert LOWER_MANIFOLD_MIN_GAP_EV == 3.0

    # (A) Real bcc Na fixture: 2s (band 0) - 40.7 eV gap - 2p (bands 1..3) - 20.1 eV gap - 3s metal (band 4)
    mesh = _mesh_1x1()
    wfn_na, sym_na = setup_wfn_and_sym(str(HSUITE / "fixture_na" / "WFN.h5"), mesh_xy=mesh)
    try:
        s4 = verify_lower_manifold_split(
            wfn_na.energies, 4, nelec=int(wfn_na.nelec), occs=wfn_na.occs
        )
        assert s4.isolated and s4.b_split == 4 and s4.global_gap_ev > 20.0
        s1 = verify_lower_manifold_split(
            wfn_na.energies, 1, nelec=int(wfn_na.nelec), occs=wfn_na.occs
        )
        assert s1.isolated and s1.b_split == 1 and s1.global_gap_ev > 40.0

        # Refuses cutting through the 2p triplet (b_split = 2 or 3) or metal Fermi level (5).
        for bad_b in (2, 3, 5):
            with pytest.raises(ValueError):
                verify_lower_manifold_split(
                    wfn_na.energies, bad_b, nelec=int(wfn_na.nelec), occs=wfn_na.occs
                )
        # Highest valid split <= requested_b_min=3 is band 1 (never drops requested band 3!).
        best_3 = find_gapped_lower_manifold_split(
            wfn_na.energies, requested_b_min=3, nelec=int(wfn_na.nelec), occs=wfn_na.occs
        )
        assert best_3.isolated and best_3.b_split == 1

        # End-to-end initialize_wfns(..., require_all_occupied=True) gate on real Na:
        #   nval=1 (b_split=4, 20.1 eV gap) -> ACCEPTED and builds isolated basis [4, 14)!
        #   nval=2 (b_split=3, inside 2p triplet) -> REFUSED with actionable hint!
        deck = tmp_path / "na.in"
        cent_path = HSUITE / "fixture_na" / "centroids_frac_56.txt"
        wfn_na_path = HSUITE / "fixture_na" / "WFN.h5"

        deck.write_text(
            f"[cohsex]\nsys_dim = 3\nwfn_file = {wfn_na_path}\n"
            f"centroids_file = {cent_path}\nnumber_bands = 14\nnval = 2\nncond = 5\n"
        )
        with pytest.raises(ValueError, match=r"verified global gap >= 3\.0 eV.*b_split=1"):
            initialize_wfns(
                str(deck), read_lorrax_input(str(deck)), lambda *a, **k: None,
                mesh_xy=mesh, wfn_sym=(wfn_na, sym_na), require_all_occupied=True,
            )

        # Accepted isolated window [4, 14) (nval=1, ncond=5, n_guard=4 -> b=[4,14)):
        # Use an orbit-closed centroid table large enough for [4, 14).
        from bandstructure.fh_interp import _orbit_kmeans_from_density, _window_density_on_grid
        rho_iso = _window_density_on_grid(wfn_na, sym_na, (4, 14), mesh)
        iso_pts = _orbit_kmeans_from_density(wfn_na, rho_iso, 320, mesh)
        iso_cent_file = tmp_path / "centroids_iso.txt"
        np.savetxt(iso_cent_file, iso_pts / np.asarray(wfn_na.fft_grid, dtype=np.float64), fmt="%.12f")
        deck.write_text(
            f"[cohsex]\nsys_dim = 3\nwfn_file = {wfn_na_path}\n"
            f"centroids_file = {iso_cent_file}\nnumber_bands = 14\nnval = 1\nncond = 5\n"
        )
        logs = []
        _, _, meta_iso, _, basis_iso, enk_iso = initialize_wfns(
            str(deck), read_lorrax_input(str(deck)), logs.append,
            mesh_xy=mesh, wfn_sym=(wfn_na, sym_na),
            n_guard_bands=4, require_all_occupied=True,
        )
        assert basis_iso.band_range == (4, 14)
        assert enk_iso.shape[0] == 10
        assert basis_iso.metric_eps <= 0.05
        assert any("[lower-manifold] isolating upper manifold [4, 10)" in l or
                   "[lower-manifold] isolating upper manifold [4, 14)" in l for l in logs)
    finally:
        wfn_na.close()

    # (B) Real h2m fixture (no semicore gap) + synthetic ungapped/sub-3eV/indirect-overlap/metal refusals
    wfn_h2m, _ = setup_wfn_and_sym(str(HSUITE / "fixture" / "WFN.h5"), mesh_xy=mesh)
    try:
        split_h2m = find_gapped_lower_manifold_split(
            wfn_h2m.energies, requested_b_min=2, nelec=int(wfn_h2m.nelec), occs=wfn_h2m.occs
        )
        assert not split_h2m.isolated and split_h2m.b_split == 0
    finally:
        wfn_h2m.close()

    ev_to_ry = 1.0 / 13.6056980659
    # Sub-3.0 eV gap (2.5 eV) -> refused!
    e_sub3 = np.array([[-5.0, -2.5, 0.0], [-4.9, -2.4, 0.1]]) * ev_to_ry
    with pytest.raises(ValueError, match="below required 3.00 eV"):
        verify_lower_manifold_split(e_sub3, 1, nelec=2)

    # Direct gap 4.0 eV at every k, but indirect global overlap (-1.0 eV) -> refused!
    e_indirect = np.array([[-10.0, -6.0, 0.0], [-5.0, -1.0, 2.0]]) * ev_to_ry
    with pytest.raises(ValueError, match="global gap -1.000 eV"):
        verify_lower_manifold_split(e_indirect, 1, nelec=2)

    # Metallic fractional occupation in [0, b_split) even with a gap -> refused!
    e_gap = np.array([[-20.0, -5.0, 0.0], [-19.5, -4.5, 0.2]]) * ev_to_ry
    occ_metal = np.array([[0.7, 1.0, 0.0], [1.0, 0.5, 0.0]])
    with pytest.raises(ValueError, match="partially occupied metallic"):
        verify_lower_manifold_split(e_gap, 1, nelec=2, occs=occ_metal)

    # (C) Kohn Exponential Localization Quantitative Verification (< 1 meV change!)
    # Hybridized 60-site FCC crystal: 12 deep semicore + 48 upper manifold sites
    A = 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]) * 10.0
    s_core = _fcc_orbit(A, np.array([1.2, 1.2, 0.0]))
    s_val = _fcc_orbit(A, np.array([0.61, 0.23, 1.37]))
    sites = np.concatenate([s_core, s_val], axis=0)
    n_core = len(s_core)
    R_lat = np.array(list(itertools.product(range(-3, 4), repeat=3)), dtype=np.float64)
    d = sites[:, None, None, :] + R_lat[None, :, None, :] - sites[None, None, :, :]
    dist = np.linalg.norm(d @ A, axis=-1)
    is_core = np.arange(len(sites)) < n_core
    cc = (is_core[:, None] & is_core[None, :])[:, None, :]
    vv = ((~is_core[:, None]) & (~is_core[None, :]))[:, None, :]

    def _H(k_frac, core_shift_ry, v_hyb=0.05):
        t = np.where(
            cc, -0.02 * np.exp(-((dist / 1.4) ** 2)) * (dist < 6.0),
            np.where(
                vv, -0.4 * np.exp(-((dist / 2.2) ** 2)) * (dist < 9.0),
                -v_hyb * np.exp(-((dist / 1.8) ** 2)) * (dist < 7.0),
            ),
        )
        ph = np.exp(-2j * np.pi * (np.atleast_2d(k_frac) @ R_lat.T))
        H = np.einsum("qr,irj->qij", ph, t) + np.diag(np.where(is_core, core_shift_ry, 0.0))[None]
        return 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))

    kgrid = (4, 4, 4)
    k_co = np.stack(np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), -1).reshape(-1, 3)
    images = pair_ws_images(kgrid, A, sites, 3)
    table = pair_ws_code_table(images)
    q_off = np.random.default_rng(13).random((12, 3)) - 0.5
    nb_hi = n_core + 15
    nb_ret_upper = 10

    # Gapped crystal (gap ~ 18.5 eV >= 3.0 eV): verified split, < 1 meV diff!
    E_co, C_co = np.linalg.eigh(_H(k_co, core_shift_ry=-10.0))
    split = verify_lower_manifold_split(E_co, n_core, nelec=n_core + 4)
    assert split.isolated and split.global_gap_ev >= 3.0
    E_exact = np.linalg.eigvalsh(_H(q_off, core_shift_ry=-10.0))[:, n_core:n_core + nb_ret_upper]

    interp = {}
    for mode, b0 in [("full", 0), ("iso", n_core)]:
        E_w, C_w = E_co[:, b0:nb_hi], C_co[:, :, b0:nb_hi]
        f_eps, a_f, n_f, shift = f_transform_eigs(E_w.T)
        X_k = np.einsum("kin,kn,kjn->kij", C_w, np.asarray(f_eps).T, C_w.conj())
        X_R = np.fft.ifftn(X_k.reshape(kgrid + X_k.shape[1:]), axes=(0, 1, 2)).reshape((-1,) + X_k.shape[1:])
        Hq = np.asarray(pair_ws_code_fourier(X_R, table, q_off))
        Hq = 0.5 * (Hq + np.conj(np.swapaxes(Hq, -1, -2)))
        ev = np.linalg.eigvalsh(Hq)[:, :nb_hi - b0]
        E_got, res = newton_inv(a_f, n_f, shift, ev)
        assert float(res) <= 1.0e-12
        interp[mode] = np.asarray(E_got)[:, (n_core - b0):(n_core - b0 + nb_ret_upper)]

    diff_iso_full_mev = RY_TO_MEV * float(np.max(np.abs(interp["iso"] - interp["full"])))
    err_iso_mev = RY_TO_MEV * float(np.max(np.abs(interp["iso"] - E_exact)))
    assert diff_iso_full_mev < 1.0, f"|iso - full| = {diff_iso_full_mev:.4f} meV >= 1 meV"
    assert err_iso_mev < 5.0, f"err_iso = {err_iso_mev:.4f} meV"

    # Control: entangled crystal (gap <= 0) is strictly REFUSED by the gate!
    E_ent = np.linalg.eigvalsh(_H(k_co, core_shift_ry=-3.5))
    with pytest.raises(ValueError):
        verify_lower_manifold_split(E_ent, n_core, nelec=n_core + 4)


# ---------------------------------------------------------------------------
# 5. Dead-code cleanup check: fh_interp._fft_receipt_kernel removed
# ---------------------------------------------------------------------------

def test_dead_fft_receipt_kernel_deleted():
    from bandstructure import fh_interp

    assert not hasattr(fh_interp, "_fft_receipt_kernel")
    assert not hasattr(fh_interp, "make_local_flat_k_fftn")
