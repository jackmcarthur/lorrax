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

`tmp/interactions.h5` (or `downfold/tmp/interactions.h5`)
:   `lorrax gw` or [`lorrax downfold`](../../utilities/downfold.md)

`WFN.h5` / `WFN_qp.h5`
:   `lorrax qe2wfn`, `pw2bgw`, `lorrax nscf`, or QSGW `lorrax gw` (`write_wfn = true`) / `lorrax rotate-wfn`

`interp_points.dat`
:   `lorrax interp-points`, GW `do_preprocessing`, or `lorrax downfold` (child table)

`eqp1.dat` / `sigma_mnk.h5` (`/qp_rotations`)
:   `lorrax gw` (optional)

`onebody.h5` (`/dipole`) / `dipole_qsgw.h5`
:   `lorrax onebody`, GW `do_preprocessing`, or QSGW `lorrax gw` (optional)

`interp_basis_<N>.h5`
:   Optional immutable IBZ H-transform basis cache with embedded `/nodes`

</div>

<div markdown>

#### Read by

BerkeleyGW-format readers
:   `eigenvectors.h5` (with `exciton_header` and `mf_header` populated; no `eps_header` or `bse_header`)

User and analysis scripts
:   `eigenvalues*.dat`, `absorption_eh.dat`, `absorption_noeh.dat`, `bse.out`

</div>

</div>

The BSE is a terminal driver in the LORRAX workflow; no downstream driver reads its output except optional `tdagw` exciton projection on `eigenvectors.h5`. Neither coarse nor fine-grid (`kgrid_fine`) BSE needs `tmp/zeta.h5`, because `tmp/interactions.h5` already carries `V_qmunu`, static `W0_qmunu`, `W0_lr/`, and embedded 2D-slab `zeta_vq_lr`. When `haydock = true`, Lanczos absorption runs inside `lorrax bse` without reading `eigenvectors.h5`; under `kgrid_fine`, band interpolation runs in memory via [htransform](../../utilities/htransform.md#how) without separate band-structure files. File layouts are documented on [Files](files.md).

## Caches and runtime {: #caches }

<span id="runtime"></span>`lorrax bse` never modifies `tmp/interactions.h5`; under `kgrid_fine`, the shared H-transform nodal basis may be reused from or cached in `interp_basis_<N>.h5` (with embedded `/nodes`).

!!! cache "Interaction bundle and JAX compile cache"
    - **`tmp/interactions.h5`:** Always reused from GW or downfolding after verifying the point hash, band window, $N_\mu$, parent $\bk$-rows, and wavefunction fingerprint; any mismatch stops the run.
    - **`W0_qmunu`:** Reused directly whenever `W0_ready` is true (or `W0_ladder_qmunu` under `bse_screening_diagrams = "w_bse"`). Screened BSE on a bare-exchange (`frequency_dependence = "hf"`) bundle stops because no static $W(0)$ was built.
    - **JAX compile cache:** Reused across runs with matching processor mesh, band window, $\bk$-grid, and JAX/FFI versions. Set `ISDF_JAX_CACHE_DIR` to choose its location, or leave it empty to disable caching ([Environment](../../using/environment.md#isdf_jax_cache_dir)).

- **Startup:** Command-line flags and `--help` are parsed before initializing JAX or MPI, so argument errors return immediately.
- **Mesh and I/O:** The solver runs on a square 2D processor grid $(P_x, P_y)$ distributed across the conduction and valence axes (`--px` and `--py` optionally verify the startup mesh), applying bare exchange directly in fused factorized form from `V_qmunu` for TDA, full BSE, and folded RPA alike. Interaction tensors are read per rank via parallel HDF5 so no rank gathers the full $V$ or $W$ matrices, and `eigenvectors.h5` is written collectively across all ranks. Launch examples are on the [Overview](index.md#recipes).
