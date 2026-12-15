---
driver: gw
page: deps
---

# Dependencies

`gw.gw_jax` What the GW driver needs and which tools read its outputs.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="deps"></div>

## Position in the workflow {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`WFN.h5` (`[system] wfn_file`)
:   QE + `pw2bgw`, or [nscf](../nscf/index.md)

`centroids_frac_<N>.txt` (`centroids_file`, auto-discovered)
:   [centroids](../../utilities/centroids.md)

`kin_ion.h5` (`kin_ion_file`)
:   [kin-ion](../../utilities/kin-ion.md)

`dipole.h5` (fixed name in run dir)
:   [dipole](../../utilities/dipole.md); skipped when `head_correction = "off"`

`parallel_transport.h5` (`parallel_transport_file`)
:   [dipole](../../utilities/dipole.md); Berry curvature for QSGW commutator $[\mathbf{A}_\bk, \Sigma_\bk]$

`tmp/isdf_tensors_<N>.h5`, `qp_wfn_rotations.h5`
:   earlier GW run (`restart = "auto"` or `true`, `sc.initial_qp_rotations_file`)

</div>

<div markdown>

#### Read by

[bse](../bse/index.md)
:   ISDF tensor bundle; `qp_wfn_rotations.h5` or `eqp1.dat` (`tmp/zeta_q.h5` optional, needed only if static $W(0)$ is rebuilt in memory or `head_minibz_average = true`)

[exciton-bands](../exciton-bands/index.md)
:   ISDF tensor bundle; `tmp/zeta_q.h5` for `--vq-mode interp`

[htransform](../../utilities/htransform.md)
:   `qp_wfn_rotations.h5` or `eqp1.dat`

[downfold](../../utilities/downfold.md)
:   ISDF tensor bundle (`tmp/zeta_q.h5` optional; transported if present)

[BerkeleyGW export](../berkeleygw-export.md)
:   ISDF tensor bundle and `tmp/zeta_q.h5` (`lorrax-epsmat`, `lorrax-bsemat`)

`gw.gw_jax`
:   ISDF tensor bundle; `qp_wfn_rotations.h5` as a QSGW seed; `WFN_qp.h5` as `wfn_file`

`gw.eqp_bgw`
:   `sigma_mnk.h5`, `kin_ion.h5` for offline `eqp` rebuilds

</div>

</div>

File layouts and formats are documented on [Files](files.md).

## Caches {: #caches }

| Cache file | Reused when | Checked provenance | On mismatch |
|---|---|---|---|
| `tmp/isdf_tensors_<N>.h5` | `[gw] restart = "auto"` (reused if present) or `true`. Legacy INI decks require explicit `restart = true`. | WFN fingerprint, $N_\mu$, centroid hashes, `number_bands_chi`, and parent $\bk$-rows. You may change `number_bands_sigma` or `ncond` without rebuilding $V_\bq$. | Stops with an error; set `restart = "fresh"` to rebuild. Static $W_0$ and head scalars refresh in place. |
| `tmp/zeta_q.h5` | Fresh fit (`restart = "fresh"` or `false`) when the fit completed cleanly and provenance is recorded. | WFN path and byte size, band windows, cutoffs, FFT grid, `zeta_rcond`, centroid coordinates, and $N_\mu$. Device count is excluded, so a fit from one GPU count can be reused on another. | Overwritten on a provenance miss. Stops with an error if a stale file has another $N_\mu$ or FFT grid, since the filename does not include $N_\mu$. |
| `tmp/mpa/<label>_tangential/` | A QSGW map finds its committed `model.h5` or a matching response bank. | Map Hamiltonian, orbitals, energies, occupations, centroids, recipe, WFN, and $V_\bq$ digest. | A partial directory is rebuilt automatically. An existing complete one-shot directory stops with an error; use `restart` or a clean directory. |
| `tmp/sigma_checkpoint_oneshot*.h5` | `restart = true` on a one-shot tangential run. | Identity hash of the $W$ digest, head, energies, options, bands, and evaluation range. | Deleted and recomputed. |

Setting `[gw] write_zeta_file = false` skips writing `tmp/zeta_q.h5` (saving ~0.4–5 TB on large grids) while keeping GW `restart = true`, `downfold`, and default `kgrid_fine` BSE working, because Stage 1 embeds the bare long-range channels `W0_lr_bare` directly in `tmp/isdf_tensors_<N>.h5`. Keep `write_zeta_file = true` only when you need BerkeleyGW `epsmat`/`bsemat` export, `exciton_bands --vq-mode interp`, `bgw_metal_q0_treatment = "bgw_q0shift"` restarts, or legacy `w_head_densify = zeta`.

## Runtime {: #runtime }

Launch `gw.gw_jax` on a square 2D GPU grid with one MPI rank per device ($P = 1, 4, 9, 16, \dots$). Large tensors such as $\zeta$, $V_\bq$, and $W$ stay distributed across the mesh and are read and written through collective parallel HDF5, so no rank ever gathers a full $N_\mu \times N_\mu$ array.

Both the native FFI libraries and collective parallel HDF5 initialize before `WFN.h5` is read ([Installation](../../using/installation.md#ffi)). Keep `<run>/tmp` on a striped scratch filesystem, for instance by symlinking `tmp` to `$PSCRATCH`, because writing collective HDF5 files onto unstriped CFS or DVS stops with an error at startup. On one Perlmutter GPU node, launch as:

```bash
source $SCRATCH/lorrax/lorrax-env.sh
srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m gw.gw_jax -i lorrax.toml
```
