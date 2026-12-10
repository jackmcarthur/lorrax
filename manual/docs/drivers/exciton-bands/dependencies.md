---
driver: exciton-bands
page: deps
---

# Dependencies

`bse.exciton_bands` Upstream producers, downstream files, caching, and runtime behavior.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="deps"></div>

## Workflow position {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`tmp/isdf_tensors_<N_mu>.h5`
:   `gw.gw_jax` or [`gw.downfold_cli`](../../utilities/downfold.md#bundle)

`zeta_q.h5`
:   `gw.gw_jax` or [`gw.downfold_cli`](../../utilities/downfold.md#zeta) (`interp` / `refit`)

`WFN.h5` / `WFN_qp.h5`
:   `psp.run_nscf`, QE + `pw2bgw`, or QSGW `gw.gw_jax`

`centroids_frac_<N>.txt`
:   `centroid.kmeans_cli` or `gw.downfold_cli` (child table)

`eqp1.dat`
:   `gw.gw_jax` (optional)

`dipole.h5`
:   `psp.get_dipole_mtxels` (only for `head_minibz_average` under `interp`)

</div>

<div markdown>

#### Read by

Terminal outputs
:   `<prefix>.dat`, `<prefix>_continuum.dat`, `<prefix>.png`, `<prefix>.out`

</div>

</div>

H-transform band interpolation runs in memory using the [htransform](../../utilities/htransform.md#how) solver and reads no external `galerkin_dft.h5`, `bandstructure.dat`, or `qp_wfn_rotations.h5` files.

## Route-dependent inputs and shared behavior {: #inputs }

<span id="shared"></span>`bse.exciton_bands` reuses the [`bse.bse_jax` loader and matvec](../bse/dependencies.md) for restart discovery, band-degeneracy checks, $\bq \to 0$ heads, `kgrid_fine` `srlr` densification, `eqp1.dat` unfolding, and device sharding. Key differences:

- **`zeta_q.h5`:** required by `--vq-mode interp` (both full-BZ and IBZ storage work when paired with IBZ `V_qmunu`) and read for metadata by `refit`; skipped by `ongrid`.
- **`WFN.h5`:** read for H-transform (and read a second time with `--refit-guard-bands` extra bands under `refit`); bypassed when every path $\bQ$ lies on the BSE grid.
- **`dipole.h5`:** used only for the finite-$\bQ$ mini-BZ exchange head tensor (`head_minibz_average = true` under `interp`), not for exciton oscillator strengths.
- **Occupied count:** taken directly from the WFN (`highest_occupied_band` is not accepted).

See [Files](files.md#inputs) for file formats.

## Caches and runtime {: #caches }

<span id="runtime"></span>No custom caches or restart files are written; the Galerkin basis and shifted conduction states rebuild each run.

!!! cache "JAX compilation cache"
    **Reused:** across matching mesh, band window, and $\bk$-grid shapes. One compiled solver handles every $\bQ$, so changing the number of path points does not trigger recompilation.<br>
    **Location:** `ISDF_JAX_CACHE_DIR` (empty disables it).

- **Startup:** CLI flags and `--help` are parsed before initializing JAX or MPI.
- **Mesh & I/O:** Runs on the square startup 2D mesh (`--px`/`--py` optionally assert it); restart and `zeta_q.h5` reads use parallel PHDF5 (`SlabIO`), and rank 0 writes all output files. Launch templates are on [Installation](../../using/installation.md#routes).
