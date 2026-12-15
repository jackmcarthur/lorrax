---
driver: bse
page: deps
---

# Dependencies

`bse.bse_jax` Upstream producers, downstream readers, caching, and runtime behavior.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="deps"></div>

## Workflow position {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`tmp/isdf_tensors_<N_mu>.h5`
:   `gw.gw_jax` (`write_restart_tensors = true`) or [`gw.downfold_cli`](../../utilities/downfold.md)

`WFN.h5` / `WFN_qp.h5`
:   `psp.run_nscf`, QE + `pw2bgw`, or QSGW `gw.gw_jax`

`centroids_frac_<N>.txt`
:   `centroid.kmeans_cli` or `gw.downfold_cli` (child table)

`eqp1.dat` / `qp_wfn_rotations.h5`
:   `gw.gw_jax` (optional)

`dipole.h5` / `dipole_qsgw.h5`
:   `psp.get_dipole_mtxels` or QSGW `gw.gw_jax` (optional)

`zeta_q.h5`
:   `gw.gw_jax` or `gw.downfold_cli` (only for an in-memory $W(0)$ rebuild or `head_minibz_average`)

</div>

<div markdown>

#### Read by

BerkeleyGW-format readers
:   `eigenvectors.h5` (with `exciton_header` and `mf_header` populated; no `eps_header` or `bse_header`)

User and analysis scripts
:   `eigenvalues*.dat`, `absorption*_eh.dat`, `absorption_haydock.h5`, `bse.out`

</div>

</div>

The BSE is a terminal driver in the LORRAX workflow: no downstream LORRAX driver reads its output. Haydock absorption runs inside `bse.bse_jax` when `haydock = true` and never reads `eigenvectors.h5`, and fine-grid band interpolation under `kgrid_fine` runs in memory using the [htransform](../../utilities/htransform.md#how) method without reading external files. Full file formats are documented on [Files](files.md).

## Caches and runtime {: #caches }

<span id="runtime"></span>`bse.bse_jax` writes no persistent cache and never modifies `tmp/isdf_tensors_*.h5`.

!!! cache "Restart tensors and JAX compile cache"
    - **`tmp/isdf_tensors_<N_mu>.h5`:** Always reused from GW or downfolding after verifying the centroid hash, band window, $N_\mu$, parent $\bk$-rows, and wavefunction fingerprint; any mismatch stops the run.
    - **`W0_qmunu`:** Reused directly whenever `W0_ready` is true. Multipole (`mpa`) bundles stop with an error because they contain no static $W(0)$; non-MPA bundles missing `W0_qmunu` rebuild static Dyson $W(0)$ in memory from the wavefunctions, centroids, `zeta_q.h5`, and head inputs without modifying the bundle.
    - **JAX compile cache:** Reused across runs with matching processor mesh, band window, $\bk$-grid, and JAX/FFI versions. Set `ISDF_JAX_CACHE_DIR` to choose its location, or leave it empty to disable caching ([Environment](../../using/environment.md#isdf_jax_cache_dir)).

- **Startup:** Command-line flags and `--help` are parsed before initializing JAX or MPI, so argument errors return immediately.
- **Mesh and I/O:** The solver runs on a square 2D processor grid $(P_x, P_y)$ distributed across the conduction and valence axes (`--px` and `--py` optionally verify the startup mesh). Restart tensors are read in parallel per rank via parallel HDF5 so no rank gathers the full $V$ or $W$ matrices, and `eigenvectors.h5` is written collectively across all ranks. Launch examples are on the [Overview](index.md#recipes).
