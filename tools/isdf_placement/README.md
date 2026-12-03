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

Second campaign (isdf_placement2_20261203):

- `place_mem.py`: `StagedObjective`, the same objective with a staged analytic adjoint instead of a tape through
  the Gram and probe contractions (drop-in for `place_nio.QObjective`); `mode="cache"` (fastest, three Gram
  factors per k on the device) or `mode="lowmem"`. `optimise_sym(..., snaps=(10, 20, 40))` keeps iterates.
  NiO, left 1-64, right 1-606, 8 k, 60^3, 33 probes per q, one A100: gradient equal to the taped one to 7e-8 at
  1056 points; at 3168 points (taped: out of memory) 2.0 s per value-and-gradient and 36 GiB peak (cache),
  4.5 s and 7.8 GiB (lowmem).
- `place_cli.py`: entry point on `place_mem` (same arguments as `place_points_cli.py`, plus
  `--gradient cache|lowmem|taped`, `--snapshots`, `--profile`, `--jobs`).
- `exact_lib.py`: small crystals only. The pair-space Coulomb tensor V_q, its spectrum (the Eckart-Young floor of
  the uncovered fraction for any N points), exact metrics of a point set without probes, the objective without
  probes (`ExactObjective`), the symmetric-sector floor for orbit-closed sets (`floor_sym`). Cache directory:
  environment variable `ISDF_EXACT_CACHE`.
- Checks: `t12_place_mem.py` (staged against taped gradient and finite differences, Si), `t13_exact_obj.py`
  (exact objective against the referee and finite differences, Si).

Known limits: `place_lib.trace_v(chunk=4)` needs the left-window size divisible by the chunk. The value of the
occupied part of `ExactObjective` carries round-off noise of about 1e-10 (absolute) at 336 Si points.
