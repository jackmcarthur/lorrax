---
driver: bse
page: deps
---

# Dependencies

`lorrax bse` (`bse.bse_jax`) Upstream producers, downstream readers, caching, and runtime behavior.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="deps"></div>

## Workflow position {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`tmp/interactions.h5`
:   `lorrax gw` (`write_restart_tensors = true`) or [`lorrax downfold`](../../utilities/downfold.md) (legacy `tmp/isdf_tensors_<N_mu>.h5` also read)

`WFN.h5` / `WFN_qp.h5`
:   `lorrax qe2wfn`, `pw2bgw`, `psp.run_nscf`, or QSGW `lorrax gw` (`write_wfn = true`) / `lorrax rotate-wfn`

`interp_points.dat`
:   `lorrax interp-points`, GW `do_preprocessing`, or `lorrax downfold` (child table; legacy `centroids_frac_<N>.txt` also read)

`eqp1.dat` / `sigma_mnk.h5` (`/qp_rotations`)
:   `lorrax gw` (optional; legacy `qp_wfn_rotations.h5` also read)

`onebody.h5` (`/dipole`) / `dipole_qsgw.h5`
:   `lorrax onebody`, GW `do_preprocessing`, or QSGW `lorrax gw` (optional; legacy `dipole.h5` also read)

`interp_basis_<N>.h5`
:   Optional immutable IBZ H-transform basis cache with embedded `/nodes` (legacy `galerkin_dft*.h5` also read)

</div>

<div markdown>

#### Read by

BerkeleyGW-format readers
:   `eigenvectors.h5` (with `exciton_header` and `mf_header` populated; no `eps_header` or `bse_header`)

User and analysis scripts
:   `eigenvalues*.dat`, `absorption*_eh.dat`, `absorption_haydock.h5`, `bse.out`

</div>

</div>

The BSE is a terminal driver in the LORRAX workflow: no downstream LORRAX driver reads its output (except optional `tdagw` exciton projection on `eigenvectors.h5`). Neither coarse BSE nor fine-grid `kgrid_fine` BSE needs `tmp/zeta.h5` (which GW skips by default via `write_zeta = false`), because `tmp/interactions.h5` carries `V_qmunu`, static `W0_qmunu`, `W0_lr/`, and embedded 2D-slab `zeta_vq_lr`. Haydock absorption runs inside `lorrax bse` when `haydock = true` and never reads `eigenvectors.h5`, and fine-grid band interpolation under `kgrid_fine` runs in memory using the [htransform](../../utilities/htransform.md#how) method without needing separate band-structure output files. Full file formats are documented on [Files](files.md).

## Caches and runtime {: #caches }

<span id="runtime"></span>`lorrax bse` never modifies `tmp/interactions.h5`; under `kgrid_fine`, the shared H-transform nodal basis may be reused from or cached in `interp_basis_<N>.h5` (with embedded `/nodes`).

!!! cache "Interaction bundle and JAX compile cache"
    - **`tmp/interactions.h5`:** Always reused from GW or downfolding after verifying the point hash, band window, $N_\mu$, parent $\bk$-rows, and wavefunction fingerprint; any mismatch stops the run.
    - **`W0_qmunu`:** Reused directly whenever `W0_ready` is true (or `W0_ladder_qmunu` under `bse_screening_diagrams = "w_bse"`). Screened BSE on a bare-exchange (`frequency_dependence = "hf"`) bundle stops because no static $W(0)$ was built.
    - **JAX compile cache:** Reused across runs with matching processor mesh, band window, $\bk$-grid, and JAX/FFI versions. Set `ISDF_JAX_CACHE_DIR` to choose its location, or leave it empty to disable caching ([Environment](../../using/environment.md#isdf_jax_cache_dir)).

- **Startup:** Command-line flags and `--help` are parsed before initializing JAX or MPI, so argument errors return immediately.
- **Mesh and I/O:** The solver runs on a square 2D processor grid $(P_x, P_y)$ distributed across the conduction and valence axes (`--px` and `--py` optionally verify the startup mesh), applying bare exchange directly in fused factorized form from `V_qmunu` for TDA, full BSE, and folded RPA alike. Interaction tensors are read per rank via parallel HDF5 so no rank gathers the full $V$ or $W$ matrices, and `eigenvectors.h5` is written collectively across all ranks. Launch examples are on the [Overview](index.md#recipes).
