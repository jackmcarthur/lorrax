"""Check of centroid.lattice_orbits on the Si (Fd-3m, 48 operations, 24 with a fractional translation) and
rock-salt short-vector cells: exact closure, special positions, and that the result feeds
centroid_source_map_and_wrap (the GW path's permutation builder) without a refusal."""
import sys
import numpy as np
import symmetry_maps as sm
from centroid.lattice_orbits import auto_lattice, fft_grid_invariant, lattice_action, unfold_on_lattice

A0 = 0.529177210544


def run(name, avec, atoms, types, fft_grid, n_rep=40, seed=0):
    R, Rinv, tau = (np.asarray(x) for x in sm.recover_atomic_space_group(avec, atoms, types))
    n_sym = len(R)
    print(f"{name}: {n_sym} operations; FFT box {fft_grid} mapped onto itself by every one: "
          f"{fft_grid_invariant(fft_grid, Rinv, tau)}")
    lattice = auto_lattice(tau)
    rng = np.random.default_rng(seed)
    reps = rng.random((n_rep, 3))
    reps[:6] = atoms[rng.integers(0, len(atoms), 6)] + 0.004 * rng.standard_normal((6, 3))   # near atoms
    reps[6:10, 0] = reps[6:10, 1] + 1e-3 * rng.standard_normal(4)                             # near a plane
    spacing = max(np.linalg.norm(avec[a]) / fft_grid[a] for a in range(3)) * A0
    rows, oid, info = unfold_on_lattice(reps, lattice, Rinv, tau, avec * A0, spacing)
    act, shift, ok = lattice_action(lattice, Rinv, tau)
    lat = np.asarray(lattice)
    keys = {tuple(r) for r in rows.tolist()}
    assert len(keys) == len(rows), "repeated rows"
    for s in range(n_sym):
        img = (rows @ act[s].T + shift[s]) % lat
        assert all(tuple(r) in keys for r in img.tolist()), f"not closed under operation {s}"
    sizes = np.bincount(oid)
    # nearest distance between distinct points (min image, brute force on a sample)
    frac = rows / lat
    d = frac[:, None, :] - frac[None, :, :]
    d -= np.round(d)
    best = np.inf
    for n in np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T:
        l = np.linalg.norm((d + n) @ (avec * A0), axis=-1)
        l[np.arange(len(rows)), np.arange(len(rows))] = np.inf
        best = min(best, l.min())
    print(f"  lattice {lattice}: {len(rows)} points, {info}; orbit sizes {sorted(set(sizes.tolist()))}; "
          f"closed under all {n_sym} operations (integer test); nearest pair {best:.3f} A "
          f"(merge distance {spacing:.3f} A)")
    # the GW path's permutation builder, BGW convention: sym_matrices = inv(Rinv), translations = 2 pi tau
    S = np.rint(np.linalg.inv(Rinv)).astype(np.int64)
    perm, wraps = sm.centroid_source_map_and_wrap(rows, S, 2 * np.pi * tau, np.asarray(lattice), extend_trs=True)
    assert np.all(np.sort(perm, axis=1) == np.arange(len(rows))), "not permutations"
    print(f"  centroid_source_map_and_wrap on the lattice: {perm.shape[0]} permutation rows, wraps in "
          f"[{wraps.min()}, {wraps.max()}]")
    # independent closure measurement in floating point (the service's verifier, a quarter-step tolerance)
    verdict = sm.verify_centroid_orbit_closure(rows / lat, S, tau=tau, tol=0.25 / float(lat.max()))
    assert verdict.closed, verdict
    # negative controls: one row removed from an orbit larger than one is no longer closed, by both tests;
    # one row moved by a single lattice step likewise
    big = int(np.flatnonzero(sizes[oid] > 1)[0])
    for broken in (np.delete(rows, big, axis=0),
                   np.concatenate([rows[:big], (rows[big:big + 1] + [1, 0, 0]) % lat, rows[big + 1:]])):
        assert not sm.verify_centroid_orbit_closure(broken / lat, S, tau=tau, tol=0.25 / float(lat.max())).closed
        try:
            sm.centroid_source_map_and_wrap(broken, S, 2 * np.pi * tau, np.asarray(lattice), extend_trs=True)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("an unclosed set was accepted by centroid_source_map_and_wrap")
    print("  negative controls: a removed row and a row moved by one lattice step are both refused")
    return R, Rinv, tau


# Si diamond, BGW basis of the laptop WFN
run("Si", np.array([[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]]) * 10.26,
    np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]), np.array([14, 14]), (36, 36, 36))
# rock salt (AFM NiO) in the short-vector cell: B1 = A1 - A2, B2 = A2 - A3, B3 = A3 of the rhombohedral cell
a = 7.88
A = a * np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
B = np.array([A[0] - A[1], A[1] - A[2], A[2]])
atoms = np.array([[0, 0, 0], [0.5, 0, 0.5], [0.25, 0.5, 0.75], [0.75, 0.5, 0.25]], float)
_, Rinv_n, tau_n = run("NiO short-vector cell, 48 x 48 x 80", B, atoms, np.array([28, 28, 8, 8]), (48, 48, 80))
run("NiO short-vector cell, 60^3", B, atoms, np.array([28, 28, 8, 8]), (60, 60, 60))
# negative control: the 48 x 48 x 80 box is not mapped onto itself, and asking for orbits on it refuses by name
try:
    unfold_on_lattice(np.random.default_rng(1).random((4, 3)), (48, 48, 80), Rinv_n, tau_n, B * A0, 0.1)
except ValueError as err:
    assert "GATE centroid_lattice_invariance" in str(err) and "why:" in str(err), err
    print("negative control: orbits on the 48 x 48 x 80 box refuse (GATE centroid_lattice_invariance)")
else:
    raise AssertionError("orbits were built on a lattice the group does not map onto itself")
# the host minimum-image twin against the selector's JAX routine it mirrors, and the time of a production-size
# unfold (265 representatives x 24 operations, the NiO selector's pool): it must stay a host-side second
import time
import jax
jax.config.update("jax_enable_x64", True)
from centroid.kmeans_isdf import (_min_image_delta, _min_image_delta_host, build_min_image_offsets,
                                  static_offsets)
metric = (B * A0) @ (B * A0).T
offs = static_offsets(build_min_image_offsets(metric))
dd = np.random.default_rng(3).uniform(-1.5, 1.5, (4000, 3))
twin = np.abs(_min_image_delta_host(dd, metric, offs) - np.asarray(_min_image_delta(dd, metric, offs))).max()
assert twin < 1e-14, twin
t0 = time.perf_counter()
rows265, _, info265 = unfold_on_lattice(np.random.default_rng(4).random((265, 3)), auto_lattice(tau_n), Rinv_n, tau_n,
                                        B * A0, 0.06)
dt = time.perf_counter() - t0
print(f"host minimum-image twin against the JAX routine: max |diff| = {twin:.1e} ({len(offs)} offsets); "
      f"unfold of 265 representatives ({len(rows265)} points): {dt:.2f} s")
assert dt < 5.0, dt
# translations typed to nine digits are the same operations on the 483840 lattice (1e-4 of a step)
act0, shift0, ok0 = lattice_action((483840,) * 3, Rinv_n, tau_n)
act1, shift1, ok1 = lattice_action((483840,) * 3, Rinv_n, tau_n + 2.3e-10)
assert ok0.all() and ok1.all() and np.array_equal(shift0, shift1)
# ... and a translation a tenth of a step off is not
assert not lattice_action((483840,) * 3, Rinv_n, tau_n + 0.1 / 483840)[2].all()
print("LATTICE_ORBITS PASS")
