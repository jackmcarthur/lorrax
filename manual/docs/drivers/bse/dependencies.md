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
:   `gw.gw_jax` or `gw.downfold_cli` (only for $W(0)$ rebuild or `head_minibz_average`)

</div>

<div markdown>

#### Read by

BerkeleyGW-format readers
:   `eigenvectors.h5` (`exciton_header` and `mf_header` populated; no `eps_header` / `bse_header`)

User / analysis scripts
:   `eigenvalues*.dat`, `absorption*_eh.dat`, `absorption_haydock.h5`, `bse.out`

</div>

</div>

`bse.bse_jax` is a terminal driver: no other LORRAX driver reads its outputs. Haydock absorption runs inside `bse.bse_jax` (`haydock = true`), and `kgrid_fine` band interpolation runs in memory using the [htransform](../../utilities/htransform.md#how) method without reading external cache files. See [Files](files.md) for formats.

## Caches and runtime {: #caches }

<span id="runtime"></span>`bse.bse_jax` writes no persistent cache and never modifies `tmp/isdf_tensors_*.h5`.

!!! cache "Restart tensors & JAX compile cache"
    - **`tmp/isdf_tensors_<N_mu>.h5`:** always reused from GW or downfold; verified against centroid hash, band window, $N_\mu$, parent $\bk$-rows, and WFN fingerprint (stops on mismatch).
    - **`W0_qmunu`:** reused when `W0_ready` is true. MPA bundles stop with an error; non-MPA bundles missing `W0_qmunu` rebuild static Dyson $W(0)$ in memory from WFN, centroids, `zeta_q.h5`, and head inputs (not written back).
    - **JAX compile cache:** reused across matching mesh, band window, $\bk$-grid, and JAX/FFI versions (`ISDF_JAX_CACHE_DIR`; empty disables it; [Environment](../../using/environment.md#isdf_jax_cache_dir)).

- **Startup:** CLI flags and `--help` are parsed before initializing JAX or MPI.
- **Mesh & I/O:** Runs on a square 2D processor grid $(P_x, P_y)$ over conduction and valence axes (`--px`/`--py` optionally assert the startup mesh). Restart tensors read per rank via PHDF5 (`SlabIO`), `eigenvectors.h5` writes collectively across all ranks, and direct-term FFT/matvec kernels pick native FFI or XLA automatically. Launch examples are on [Overview](index.md#recipes).
