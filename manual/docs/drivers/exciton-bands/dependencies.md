---
driver: exciton-bands
page: deps
---

# Dependencies

`lorrax exciton-bands` (`bse.exciton_bands`) Upstream producers, downstream files, caching, and runtime behavior.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="deps"></div>

## Workflow position {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`tmp/interactions.h5`
:   `lorrax gw` or [`lorrax downfold`](../../utilities/downfold.md#bundle) (legacy `tmp/isdf_tensors_<N_mu>.h5` also read)

`WFN.h5` / `WFN_qp.h5`
:   `lorrax qe2wfn`, `pw2bgw`, `psp.run_nscf`, or QSGW `lorrax gw` (`write_wfn = true`) / `lorrax rotate-wfn`

`interp_points.dat`
:   `lorrax interp-points`, GW `do_preprocessing`, or `lorrax downfold` (child table; legacy `centroids_frac_<N>.txt` also read)

`eqp1.dat`
:   `lorrax gw` (optional)

`onebody.h5` (`/dipole`)
:   `lorrax onebody` or GW `do_preprocessing` (only for `head_minibz_average = true` under `interp`; legacy `dipole.h5` also read)

`interp_basis_<N>.h5`
:   Optional immutable IBZ H-transform basis cache with embedded `/nodes` (legacy `galerkin_dft*.h5` also read)

</div>

<div markdown>

#### Read by

Terminal outputs
:   `<prefix>.dat`, `<prefix>_continuum.dat`, `<prefix>.png`, `<prefix>.out`

</div>

</div>

The H-transform is not a separate preprocessing step: `lorrax exciton-bands` builds (or reuses from `interp_basis_<N>.h5`) the nodal basis and interpolates shifted states in memory using the [htransform](../../utilities/htransform.md#how) machinery, without reading `bandstructure.dat` or rotated QSGW wavefunctions from `sigma_mnk.h5` (`/qp_rotations`).

## Route-dependent inputs and shared behavior {: #inputs }

<span id="shared"></span>`lorrax exciton-bands` shares its $\bQ$-independent loader and matrix-free action with [`lorrax bse`](../bse/dependencies.md), including restart-bundle discovery, multiplet checks, $\bq \to 0$ head handling, fine-grid `srlr` densification, `eqp1.dat` unfolding, fused factorized exchange from $V_\bQ$, and 2D device sharding. Four inputs behave differently across the two drivers:

- **Zeta-free `tmp/interactions.h5`:** Neither `ongrid`, `refit`, nor `interp` requires `tmp/zeta.h5` (which GW skips by default via `write_zeta = false`). `interp` reads the embedded low-$\bG$ slab shells `zeta_vq_lr` directly from `tmp/interactions.h5`, `refit` reads the embedded fit metadata (`r_mu_fft_idx` and `zeta_fit_provenance`), and `ongrid` reads `V_qmunu` alone (legacy pre-1.0 bundles without embedded metadata fall back to `tmp/zeta.h5` / `tmp/zeta_q.h5` if present).
- **`WFN.h5`:** Read for H-transform interpolation, and read a second time with `--refit-guard-bands` extra bands under `refit`, unless every path $\bQ$ lies on the BSE grid.
- **`onebody.h5` (`/dipole`):** Used exclusively for the finite-$\bQ$ mini-BZ exchange head tensor (`head_minibz_average = true` under `interp`), rather than for exciton oscillator strengths.
- **Occupied count:** Taken directly from `WFN.h5` (`highest_occupied_band` is not accepted).

File formats are detailed on [Files](files.md#inputs).

## Caches and runtime {: #caches }

<span id="runtime"></span>The driver never modifies `tmp/interactions.h5`; refitted $\zeta'_\bQ$ and shifted conduction states are built in memory on each run, while the shared IBZ H-transform nodal basis may be reused from or cached in `interp_basis_<N>.h5` (with embedded `/nodes`).

!!! cache "JAX compile cache"
    Reused across runs with matching processor mesh, band window, and $\bk$-grid shapes. Because a single compiled solver runs across every $\bQ$ on the path, changing the path length does not trigger recompilation. Set `ISDF_JAX_CACHE_DIR` to move the cache, or set it empty to disable caching ([Environment](../../using/environment.md#isdf_jax_cache_dir)).

- **Startup:** Command-line flags and `--help` are parsed before initializing JAX or MPI, so usage errors return immediately.
- **Mesh and I/O:** Runs on the square startup 2D processor grid (`--px` and `--py` optionally verify it) with automatic dense linear algebra routing. `tmp/interactions.h5` is read per rank via parallel HDF5, and rank 0 writes all output files. Launch templates are on [Installation](../../using/installation.md#routes).
