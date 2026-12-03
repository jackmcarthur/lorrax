# ISDF point placement prototype (campaign isdf_placement_20261202)

Prototype beside the production centroid selection; nothing in `src/` imports it. Run from this directory
(flat imports) with a JAX + h5py + scipy Python.

Entry point: `place_points_cli.py WFN.h5 centroids_in.txt centroids_out.txt --left 0:64 --right 0:606
[--mode sym|free] [--objective mix|x|v]` refines a LORRAX centroid file by L-BFGS on a Coulomb-weighted
objective and writes a centroid file plus `<out>.json` (objective before / after, timings, device peak).

- `place_lib.py`: objectives. `v` = J_v, uncovered fraction of the Coulomb tensor of the pairs left x right;
  `x` = J_x, Coulomb norm of the fit residual of the pairs left x occupied; `mix` = (J_v + J_x)/2 (default).
  Stochastic Coulomb probes are projected on the FFT grid once; after that only the wavefunction values and
  gradients at the points are needed.
- `place_nio.py`, `nio_lib.py`: full-zone WFN.h5 driver on one GPU (written for NiO 2x2x2; the default paths
  `NIO_WFN` and `CACHE` in `nio_lib.py` are campaign paths, override them).
- `greedy_lib.py`: Coulomb-greedy admission of grid orbits (mixed multiplicities) and exchange moves.
- `offgrid_lib.py`, `opt_lib.py`, `select_lib.py`, `exp_common.py`: off-grid evaluation of the wavefunctions,
  the earlier unit-weight refinement, production-like selection, shared experiment helpers (earlier lane
  isdf_offgrid_20261201).
- Checks: `t10_probes.py` (probe estimate of J_v against the exact full-grid value), `t11_place_cli.py`
  (CLI end to end on a small case).

Known limits: `place_lib.trace_v(chunk=4)` needs the left-window size divisible by the chunk; a 3168-point
NiO set does not fit one 80 GB A100.
