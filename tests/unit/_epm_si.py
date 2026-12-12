"""Test-only model crystal: Cohen–Bergstresser empirical-pseudopotential silicon.

A dense, complete reference for ``gw.sigma_high_band``: every band of a
plane-wave H_k at every k of a Γ-centred grid (dense ``eigh``), a least-squares
ISDF basis fitted on the retained pairs only, and the k − q / umklapp tables.
Spinless (ns = 1), Ry and bohr throughout.  Never imported by ``src/``.

Cohen & Bergstresser, Phys. Rev. 141, 789 (1966): a = 10.26 bohr, form
factors V_S(|G|²) = −0.21, 0.04, 0.08 Ry at |G|² = 3, 8, 11 (2π/a)², with the
structure factor cos(G·τ), τ = a(1,1,1)/8.
"""
from types import SimpleNamespace as NS

import numpy as np

A_SI = 10.26
_FORM = {3: -0.21, 8: 0.04, 11: 0.08}


def _miller_box(grid):
    rng = [np.fft.fftfreq(int(n), 1.0 / int(n)).astype(int) for n in grid]
    m = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
    return m


def _sphere(kfrac, bvec, grid, ecut):
    """Miller rows, flat box indices and |k+G|² of {G : |k+G|² ≤ ecut}."""
    m = _miller_box(grid)
    kg = (m + kfrac) @ bvec
    e = np.einsum("gi,gi->g", kg, kg)
    sel = np.nonzero(e <= ecut)[0]
    sel = sel[np.argsort(e[sel], kind="stable")]
    flat = np.ravel_multi_index(tuple((m[sel] % np.asarray(grid)).T), tuple(grid))
    return m[sel], flat.astype(np.int64), e[sel]


def build(kgrid=(2, 2, 2), grid=(12, 12, 12), ecut_wfc=5.0, ecut_rho=5.0,
          n_retained=8, n_mu=36, seed=3):
    """The model run: orbitals, spectra, ISDF basis and tables (host NumPy)."""
    a = A_SI
    avec = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    bvec = 2 * np.pi * np.linalg.inv(avec).T
    omega = abs(np.linalg.det(avec))
    tau = a / 8.0 * np.ones(3)
    unit = (2 * np.pi / a) ** 2

    def vloc(dm):                       # V(G - G') at Miller differences
        g = dm @ bvec
        s = np.rint(np.einsum("...i,...i->...", g, g) / unit).astype(int)
        val = np.zeros(s.shape)
        for k, v in _FORM.items():
            val = np.where(s == k, v, val)
        return val * np.cos(g @ tau)

    nk = int(np.prod(kgrid))
    kfrac = np.stack(np.unravel_index(np.arange(nk), kgrid), 1) / np.asarray(kgrid, float)
    sph, H, E, U = [], [], [], []
    for k in range(nk):
        m, flat, kin = _sphere(kfrac[k], bvec, grid, ecut_wfc)
        h = np.diag(kin).astype(complex) + vloc(m[:, None, :] - m[None, :, :])
        e, u = np.linalg.eigh(h)
        sph.append(NS(miller=m, flat=flat)); H.append(h); E.append(e); U.append(u)
    # k - q tables on the Γ-centred grid: k - q = k' + G0
    kmq = np.zeros((nk, nk), int)
    G0 = np.zeros((nk, nk, 3), int)
    for q in range(nk):
        for k in range(nk):
            d = kfrac[k] - kfrac[q]
            kp = np.mod(np.rint(d * kgrid), kgrid).astype(int)
            ik = int(np.ravel_multi_index(tuple(kp), kgrid))
            kmq[q, k] = ik
            G0[q, k] = np.rint(d - kfrac[ik]).astype(int)
    run = NS(kgrid=tuple(kgrid), grid=tuple(grid), nk=nk, kfrac=kfrac, bvec=bvec,
             omega=omega, sph=sph, H=H, E=E, U=U, kmq=kmq, G0=G0,
             n_retained=int(n_retained), ecut_rho=ecut_rho)
    run.dsph, run.v = [], []
    for q in range(nk):
        m, flat, g2 = _sphere(kfrac[q], bvec, grid, ecut_rho)
        v = np.where(g2 > 1e-12, 8 * np.pi / (omega * np.where(g2 > 1e-12, g2, 1.0)), 0.0)
        run.dsph.append(NS(miller=m, flat=flat)); run.v.append(v)
    rng = np.random.default_rng(seed)
    n_r = int(np.prod(grid))
    run.centroids = np.sort(rng.choice(n_r, int(n_mu), replace=False))
    run.Z = [_fit_zeta(run, q) for q in range(nk)]
    return run


def box(run, k, coef):
    """``(…, nG_k)`` -> ``(…, n_r)`` φ(r) = Σ_G u(G) e^{iG·r} on the flat box."""
    n_r = int(np.prod(run.grid))
    b = np.zeros(coef.shape[:-1] + (n_r,), complex)
    b[..., run.sph[k].flat] = coef
    return np.fft.ifftn(b.reshape(coef.shape[:-1] + run.grid), axes=(-3, -2, -1),
                        norm="forward").reshape(coef.shape[:-1] + (n_r,))


def phase(run, G0):
    rr = np.stack(np.meshgrid(*[np.arange(n) / n for n in run.grid], indexing="ij"), -1)
    return np.exp(2j * np.pi * rr.reshape(-1, 3) @ np.asarray(G0, float))


def _fit_zeta(run, q):
    """Least-squares ISDF ζ_q on the retained pairs, returned on the density sphere."""
    L = run.n_retained
    P = []
    for k in range(run.nk):
        kp = run.kmq[q, k]
        pk = box(run, k, run.U[k][:, :L].T)
        pp = box(run, kp, run.U[kp][:, :L].T)
        ph = phase(run, run.G0[q, k])                          # e^{iG0.r}, k - q = k' + G0
        P.append((pk[:, None, :] * np.conj(pp)[None] * ph).reshape(-1, pk.shape[-1]))
    P = np.concatenate(P).T                                     # (n_r, n_pair)
    C = P[run.centroids]                                        # (n_mu, n_pair)
    zeta = np.linalg.lstsq(C.T, P.T, rcond=1e-12)[0].T          # (n_r, n_mu)
    ft = np.fft.fftn(zeta.T.reshape((-1,) + run.grid), axes=(-3, -2, -1), norm="forward")
    return ft.reshape(zeta.shape[1], -1)[:, run.dsph[q].flat].T  # (D, n_mu)
