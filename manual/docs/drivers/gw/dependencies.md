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
:   earlier GW run (`restart = "auto"` / `true`, `sc.initial_qp_rotations_file`)

</div>

<div markdown>

#### Read by

[bse](../bse/index.md)
:   ISDF tensor bundle; `qp_wfn_rotations.h5` or `eqp1.dat`; `tmp/zeta_q.h5` (if $W_0$ rebuilt)

[exciton-bands](../exciton-bands/index.md)
:   ISDF tensor bundle; `tmp/zeta_q.h5` for $V_\bq$ interpolation

[htransform](../../utilities/htransform.md)
:   `qp_wfn_rotations.h5` or `eqp1.dat`

[downfold](../../utilities/downfold.md)
:   ISDF tensor bundle; `tmp/zeta_q.h5` when present

`gw.gw_jax`
:   ISDF tensor bundle; `qp_wfn_rotations.h5` (QSGW seed); `WFN_qp.h5` as `wfn_file`

`gw.eqp_bgw`
:   `sigma_mnk.h5`, `kin_ion.h5` (offline `eqp` rebuild)

</div>

</div>

File layouts are documented on [Files](files.md).

## Caches {: #caches }

| Cache file | Reused when | Checked provenance | On mismatch |
|---|---|---|---|
| `tmp/isdf_tensors_<N>.h5` | `[gw] restart = "auto"` (auto-detected if present) or `true` (legacy INI requires `restart = true`). | WFN fingerprint, $N_\mu$, centroid hashes, `number_bands_chi`, parent k-rows. Changing `number_bands_sigma` or `ncond` is allowed without rebuilding $V_\bq$. | Raises an error; set `restart = "fresh"` to rebuild. $W_0$ and head scalars refresh in place. |
| `tmp/zeta_q.h5` | Fresh fit (`restart = false`) with `zeta_is_done = true` and `fit_provenance` present; gated by `[expert] write_zeta_file` (default `true`, inside `write_restart_tensors = true`). | WFN path/size, band windows, cutoffs, FFT grid, `zeta_rcond`, centroid table, and $N_\mu$ (independent of GPU count). | Overwritten on provenance miss; raises an error if a stale file has a different $N_\mu$ or FFT grid (not namespaced by $N_\mu$). With `write_zeta_file = false`, bare long-range channels stay in host memory during the run so `W0_lr/` is still written into `tmp/isdf_tensors_<N>.h5` (while `restart`, `exciton_bands`, and BGW exports require `tmp/zeta_q.h5`). |
| `tmp/mpa/<label>_tangential/` | QSGW map finds its committed `model.h5` or matching response bank. | Map Hamiltonian, orbitals, energies, occupations, centroids, recipe, WFN, and $V_\bq$ digest. | Partial directory is rebuilt. An existing complete one-shot directory raises an error—use `restart` or a clean directory. |
| `tmp/sigma_checkpoint_oneshot*.h5` | `restart = true` on a one-shot tangential run. | Identity hash of $W$ digest, head, energies, options, bands, and evaluation range. | Deleted and recomputed. |

## Runtime {: #runtime }

- **Square 2D GPU grid:** Launch one MPI rank per GPU ($P = 1, 4, 9, 16, \dots$). Large tensors ($\zeta$, $V_\bq$, $W$) are sharded across the mesh and read/written collectively via parallel HDF5 (SlabIO); no rank gathers a full $N_\mu \times N_\mu$ array.
- **Native FFI & scratch storage:** Both native FFI libraries and collective parallel HDF5 initialize before reading `WFN.h5` ([Installation](../../using/installation.md#ffi)). Keep `<run>/tmp` on striped scratch (e.g., symlinked to `$PSCRATCH`); unstriped CFS/DVS stops with an error before collective HDF5 writes.
- **Perlmutter one-node launch:**
  ```bash
  source $SCRATCH/lorrax/lorrax-env.sh
  srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m gw.gw_jax -i lorrax.toml
  ```
