"""Check of the prototype sampler: gflat_to_rmu at points of a centroid lattice that is not the FFT box,
against an explicit Fourier sum (same construction as tests/test_wfn_fft_scan_reference.py, one device).

Three code paths are exercised and named in the output:
  box     the lattice is the FFT box (main: sphere -> box, inverse FFT, cell gather)
  cbox    the lattice is another box that holds the sphere: the same box path on that box
  direct  the direct plane-wave sum
The code chooses between cbox and direct by cost (wfn_transforms._CBOX_PAIRS_PER_CELL); here each is forced
in turn on the same points (CBOX, DIRECT), and the shipped rule (RULE) is run on the lattices it must send to
the direct sum.
"""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
from jax.sharding import Mesh, NamedSharding
from common.wfn_layout import band_sphere_spec
import common.wfn_transforms as wt
from common.wfn_transforms import gflat_to_rmu
from common.gvec_fft_box import box_cells_to_miller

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

# the cell -> Miller routine against numpy's fftfreq
ax = [np.fft.fftfreq(n, 1.0 / n).astype(int) for n in grid]
ref_miller = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
got, live = box_cells_to_miller(np.arange(total + 3), grid)
assert np.array_equal(got[:total], ref_miller) and live[:total].all() and not live[total:].any()
assert not got[total:].any()
print("box_cells_to_miller equals numpy fftfreq on every cell of", grid)


def oracle(lattice, rmu, phase, norm_scale):
    out = np.zeros((nk, nb, ns, len(rmu)), complex)
    u = rmu / np.asarray(lattice, float)
    for ik in range(nk):
        miller = ref_miller[gidx[ik, :20]]
        out[ik] = np.einsum("bsg,gm->bsm", psi_host[ik, :, :, :20], np.exp(2j * np.pi * miller @ u.T)) * norm_scale
        if phase:
            out[ik] *= np.exp(2j * np.pi * u @ kvec[ik])
    return out


RULE = wt._CBOX_PAIRS_PER_CELL        # the cost rule as shipped
CBOX, DIRECT = 0.0, float("inf")      # force the centroid-box FFT (when the sphere fits) / the direct sum


def run(lattice, rmu, phase, norm, cs, pairs_per_cell):
    wt._CBOX_PAIRS_PER_CELL = pairs_per_cell
    try:
        return np.asarray(gflat_to_rmu(psi, gidx.astype(np.int32), rmu, mesh=mesh, fft_grid=grid, norm=norm,
                                       chunk_size=cs, kvecs_frac=kvec if phase else None, lattice=lattice))
    finally:
        wt._CBOX_PAIRS_PER_CELL = RULE


worst = {"box": 0.0, "cbox": 0.0, "direct": 0.0}
scales = {"ortho": 1 / np.sqrt(total), "backward": 1 / total}
# 1. box cells
cells = np.column_stack(np.unravel_index(rng.choice(total, 17, replace=False), grid)).astype(np.int32)
for phase in (False, True):
    for norm, sc in scales.items():
        for cs in (1, 2, 3, 5, nk * nb):
            a = run(grid, cells, phase, norm, cs, RULE)
            worst["box"] = max(worst["box"], np.abs(a - oracle(grid, cells, phase, sc)).max())
# 2. lattices that hold the sphere (|G| <= 3, 2, 2 here): the box path on the lattice, and the direct sum forced
for lattice in ((14, 10, 8), (8, 6, 6), (9, 7, 5), (10, 12, 9)):
    rmu = np.column_stack([rng.integers(0, m, 29) for m in lattice]).astype(np.int32)
    rmu[0], rmu[1] = 0, np.asarray(lattice) - 1                 # first and last rows of the lattice
    for phase in (False, True):
        for norm, sc in scales.items():
            for cs in (1, 3, nk * nb):
                ref = oracle(lattice, rmu, phase, sc)
                worst["cbox"] = max(worst["cbox"], np.abs(run(lattice, rmu, phase, norm, cs, CBOX) - ref).max())
                worst["direct"] = max(worst["direct"], np.abs(run(lattice, rmu, phase, norm, cs, DIRECT) - ref).max())
# 3. lattices that do not hold the sphere or are too large to transform on: the direct sum
for lattice in ((483840,) * 3, (2 ** 21,) * 3, (60, 60, 60), (5, 4, 3), (3, 3, 3)):
    rmu = np.column_stack([rng.integers(0, m, 29) for m in lattice]).astype(np.int32)
    rmu[0], rmu[1] = 0, np.asarray(lattice) - 1
    for phase in (False, True):
        for norm, sc in scales.items():
            for cs in (1, 3, nk * nb):
                worst["direct"] = max(worst["direct"],
                                      np.abs(run(lattice, rmu, phase, norm, cs, RULE) - oracle(lattice, rmu, phase, sc)).max())
# 4. the direct sum over several centroid tiles with a ragged last one: the tile bound made small, so that
#    29 points take 2 to 5 tiles depending on the band chunk (one tile in every case above)
import runtime.tiles as tiles
tile_bytes = tiles.TILE_BYTES
tiles.TILE_BYTES = 16 * ng * 3 * 7
try:
    worst["tiled"] = 0.0
    for lattice in ((483840,) * 3, (9, 7, 5)):
        rmu = np.column_stack([rng.integers(0, m, 29) for m in lattice]).astype(np.int32)
        for phase in (False, True):
            for cs in (1, 3, 5, nk * nb):
                worst["tiled"] = max(worst["tiled"], np.abs(
                    run(lattice, rmu, phase, "ortho", cs, DIRECT) - oracle(lattice, rmu, phase, scales["ortho"])).max())
finally:
    tiles.TILE_BYTES = tile_bytes
# 5. negative control: the oracle at the neighbouring lattice point is far from the sampler's value, so a
#    row misread by one lattice step would not pass
lattice = (9, 7, 5)
rmu = np.column_stack([rng.integers(0, m, 29) for m in lattice]).astype(np.int32)
shifted = (rmu + 1) % np.asarray(lattice)
off = np.abs(run(lattice, rmu, True, "ortho", 3, CBOX) - oracle(lattice, shifted, True, scales["ortho"])).max()
assert off > 1e-2, off
print(f"negative control (rows shifted by one lattice step): max |diff| = {off:.2e}")
for name, w in worst.items():
    print(f"{name:6s} path against the explicit Fourier sum: max |diff| = {w:.2e}")
    assert w < 2e-13, name
print("GFLAT_OFFBOX PASS")
