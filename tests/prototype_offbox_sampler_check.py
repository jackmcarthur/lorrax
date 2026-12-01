"""Check of the prototype sampler: gflat_to_rmu at points of a centroid lattice that is not the FFT box,
against an explicit Fourier sum (same construction as tests/test_wfn_fft_scan_reference.py, one device)."""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from common.wfn_layout import band_sphere_spec
from common.wfn_transforms import gflat_to_rmu

mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
grid = (7, 5, 4)
total, nk, ns, ng, nb = int(np.prod(grid)), 3, 2, 23, 4
k, b, s, g = np.ix_(np.arange(nk), np.arange(nb), np.arange(ns), np.arange(ng))
psi_host = np.sin(.21 * k + .17 * b + .13 * s + .07 * g) + 1j * np.cos(.19 * k - .23 * b + .29 * s + .11 * g)
gidx = (np.arange(ng)[None, :] * 13 + np.arange(nk)[:, None] * 17) % total
gidx[:, 20:] = total + np.arange(20, ng)                      # three pad slots per k
kvec = np.array([[.137, -.23, .31], [.41, .17, -.11], [-.19, .37, .07]])
psi = jax.device_put(psi_host, NamedSharding(mesh, band_sphere_spec()))
rng = np.random.default_rng(504)


def oracle(lattice, rmu, phase, norm_scale):
    out = np.zeros((nk, nb, ns, len(rmu)), complex)
    u = rmu / np.asarray(lattice, float)
    for ik in range(nk):
        cells = np.column_stack(np.unravel_index(gidx[ik, :20], grid))
        miller = np.where(2 * cells >= np.asarray(grid), cells - np.asarray(grid), cells)
        out[ik] = np.einsum("bsg,gm->bsm", psi_host[ik, :, :, :20], np.exp(2j * np.pi * miller @ u.T)) * norm_scale
        if phase:
            out[ik] *= np.exp(2j * np.pi * u @ kvec[ik])
    return out


worst = 0.0
# 1. box cells, then the same points written on the doubled lattice: the two code paths must agree
cells = np.column_stack(np.unravel_index(rng.choice(total, 17, replace=False), grid)).astype(np.int32)
for phase in (False, True):
    for cs in (1, 2, 3, 5, nk * nb):
        a = np.asarray(gflat_to_rmu(psi, gidx.astype(np.int32), cells, mesh=mesh, fft_grid=grid, norm="ortho",
                                    chunk_size=cs, kvecs_frac=kvec if phase else None, lattice=grid))
        b2 = np.asarray(gflat_to_rmu(psi, gidx.astype(np.int32), 2 * cells, mesh=mesh, fft_grid=grid, norm="ortho",
                                     chunk_size=cs, kvecs_frac=kvec if phase else None,
                                     lattice=tuple(2 * n for n in grid)))
        ref = oracle(grid, cells, phase, 1 / np.sqrt(total))
        worst = max(worst, np.abs(a - ref).max(), np.abs(b2 - ref).max(), np.abs(a - b2).max())
print(f"box cells: FFT path vs direct sum on the doubled lattice vs oracle, max |diff| = {worst:.2e}")
assert worst < 2e-13

# 2. points of a fine lattice that are not box cells
worst = 0.0
for lattice in ((483840,) * 3, (60, 60, 60), (9, 11, 13)):
    rmu = np.column_stack([rng.integers(0, m, 29) for m in lattice]).astype(np.int32)
    for phase in (False, True):
        for norm, sc in (("ortho", 1 / np.sqrt(total)), ("backward", 1 / total)):
            for cs in (1, 3, nk * nb):
                a = np.asarray(gflat_to_rmu(psi, gidx.astype(np.int32), rmu, mesh=mesh, fft_grid=grid, norm=norm,
                                            chunk_size=cs, kvecs_frac=kvec if phase else None, lattice=lattice))
                worst = max(worst, np.abs(a - oracle(lattice, rmu, phase, sc)).max())
print(f"off-box lattice points vs explicit Fourier sum, max |diff| = {worst:.2e}")
assert worst < 2e-13
print("GFLAT_OFFBOX PASS")
