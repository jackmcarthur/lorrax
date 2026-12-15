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
:   `gw.gw_jax` or [`gw.downfold_cli`](../../utilities/downfold.md#zeta) (`interp` and `refit`)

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

The H-transform is not a separate preprocessing step: `bse.exciton_bands` builds the Galerkin basis and interpolates shifted states in memory using the [htransform](../../utilities/htransform.md#how) machinery, without reading external `galerkin_dft.h5`, `bandstructure.dat`, or `qp_wfn_rotations.h5` files.

## Route-dependent inputs and shared behavior {: #inputs }

<span id="shared"></span>`bse.exciton_bands` shares its $\bQ$-independent loader and matrix-free action with [`bse.bse_jax`](../bse/dependencies.md), including restart-bundle discovery, multiplet checks, $\bq \to 0$ head handling, fine-grid `srlr` densification, `eqp1.dat` unfolding, and 2D device sharding. Four inputs behave differently across the two drivers:

- **`zeta_q.h5`:** Required by `--vq-mode interp` (supporting both full-BZ and IBZ storage when paired with IBZ `V_qmunu`) and read for metadata by `refit`; skipped completely by `ongrid`.
- **`WFN.h5`:** Read for H-transform interpolation, and read a second time with `--refit-guard-bands` extra bands under `refit`, unless every path $\bQ$ lies on the BSE grid.
- **`dipole.h5`:** Used exclusively for the finite-$\bQ$ mini-BZ exchange head tensor (`head_minibz_average = true` under `interp`), rather than for exciton oscillator strengths.
- **Occupied count:** Taken directly from `WFN.h5` (`highest_occupied_band` is not accepted).

File formats are detailed on [Files](files.md#inputs).

## Caches and runtime {: #caches }

<span id="runtime"></span>The driver writes no custom caches or restart files; the Galerkin basis, refitted $\zeta'_\bQ$, and shifted conduction states are built in memory on each run.

!!! cache "JAX compile cache"
    Reused across runs with matching processor mesh, band window, and $\bk$-grid shapes. Because a single compiled solver runs across every $\bQ$ on the path, changing the path length does not trigger recompilation. Set `ISDF_JAX_CACHE_DIR` to move the cache, or set it empty to disable caching ([Environment](../../using/environment.md#isdf_jax_cache_dir)).

- **Startup:** Command-line flags and `--help` are parsed before initializing JAX or MPI, so usage errors return immediately.
- **Mesh and I/O:** Runs on the square startup 2D processor grid (`--px` and `--py` optionally verify it). Restart tensors and `zeta_q.h5` are read per rank via parallel HDF5, and rank 0 writes all output files. Launch templates are on [Installation](../../using/installation.md#routes).
