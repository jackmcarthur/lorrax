---
driver: gw
page: deps
---

# Dependencies

`lorrax gw` (`gw.gw_jax`) What the GW driver needs and which tools read its outputs.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="deps"></div>

## Position in the workflow {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`WFN.h5` (`[system] wfn_file`)
:   [`lorrax qe2wfn`](../../utilities/qe2wfn.md), `pw2bgw`, or [nscf](../nscf/index.md)

`interp_points.dat` (`interp_points_file`, auto-discovered)
:   [`lorrax interp-points`](../../utilities/centroids.md) or inline `restart = "do_preprocessing"`

`onebody.h5` (`onebody_file`, auto-discovered)
:   [`lorrax onebody`](../../utilities/kin-ion.md) or inline `restart = "do_preprocessing"` — holds `/kin_ion`, `/dipole` (skipped when `head_correction = "off"`), `/parallel_transport` (Berry curvature for QSGW), and optional `/hall`

`tmp/interactions.h5`, `sigma_mnk.h5` (`/qp_rotations`)
:   earlier GW run (`restart = "auto" | "do_preprocessing" | true`, `sc.initial_qp_rotations_file`)

</div>

<div markdown>

#### Read by

[`lorrax bse`](../bse/index.md)
:   `tmp/interactions.h5`; `sigma_mnk.h5` (`/qp_rotations`) or `eqp1.dat` (no `tmp/zeta.h5` needed)

[`lorrax exciton-bands`](../exciton-bands/index.md)
:   `tmp/interactions.h5`; `eqp1.dat` (zeta-free across `ongrid`, `refit`, and `interp` via embedded `zeta_vq_lr` + fit metadata)

[`lorrax bands`](../../utilities/htransform.md)
:   `sigma_mnk.h5` (`/qp_rotations`) or `eqp1.dat`

[`lorrax downfold`](../../utilities/downfold.md)
:   `tmp/interactions.h5` (zeta-free; transports `tmp/zeta.h5` only if present)

[BerkeleyGW export](../berkeleygw-export.md)
:   `tmp/interactions.h5` **and** `tmp/zeta.h5` (`lorrax epsmat`, `lorrax bsemat`)

`lorrax gw`
:   `tmp/interactions.h5`; `sigma_mnk.h5` (`/qp_rotations`) as a QSGW seed; `WFN_qp.h5` as `wfn_file`

`python -m gw.eqp_bgw`
:   `sigma_mnk.h5` and `onebody.h5` (`/kin_ion`) for offline `eqp` rebuilds

</div>

</div>

File layouts and formats are documented on [Files](files.md).

## Caches {: #caches }

| Cache file | Reused when | Checked provenance | On mismatch |
|---|---|---|---|
| `tmp/interactions.h5` | `[gw] restart = "auto"`, `"do_preprocessing"`, or `true`. | WFN fingerprint, $N_\mu$, point hashes, `number_bands_chi`, `screened_coulomb_cutoff`, and parent $\bk$-rows. You can change `number_bands_sigma` or `ncond` without rebuilding $V_\bq$. | Stops on `restart = true`; rebuilds on `"auto"` / `"do_preprocessing"`. Static $W_0$ and head scalars refresh in place. |
| `tmp/zeta.h5` | Only written when `[gw] write_zeta = true` (default `false`); reused on fresh fits or strict restarts when committed and matching. | WFN path and byte size, band windows, cutoffs, FFT grid, `zeta_rcond`, point coordinates, and $N_\mu$. Device count is excluded, so a fit transfers across GPU counts. | Overwritten on a fresh provenance miss; backfilled without touching `W0_qmunu` on `restart = true` + `write_zeta = true`. |
| `tmp/screening/` | A restart or QSGW map finds its committed `model.h5` or a matching response bank. | Map Hamiltonian, orbitals, energies, occupations, points, recipe, WFN, and $V_\bq$ digest. | Partial directories rebuild automatically; complete mismatched directories rebuild or stop under strict restart. |
| `tmp/sigma_checkpoint_oneshot*.h5` | Restart on a one-shot tangential run (`tmp/cd_checkpoint.h5` under `cd_checkpoint = "resume"`). | Identity hash of the $W$ digest, head, energies, options, bands, and evaluation range. | Deleted and recomputed. |
| `tmp/sc_seed/sc_checkpoint.h5` + `tmp/sc_seed/sigma_mnk.h5` | QSGW restart or warm seed pointing to `tmp/sc_seed/`. | Deck, WFN, band range, Anderson depth, and seed SHA-256. | Falls back to a warm-seed start or stops on WFN mismatch. |

By default, `[gw] write_zeta = false` skips writing `tmp/zeta.h5` (saving ~0.4–5 TB on large grids). Stage 1 embeds `W0_lr_bare`, the low-$\bG$ slab shells `zeta_vq_lr`, and fit metadata inside `tmp/interactions.h5`, so GW restarts, `lorrax downfold`, `lorrax bse` (including `kgrid_fine`), and `lorrax exciton-bands` never need `tmp/zeta.h5`. Enable `write_zeta = true` only for BerkeleyGW plane-wave exports (`lorrax epsmat`, `lorrax bsemat`), or backfill it afterward with `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"`.

## Runtime {: #runtime }

Launch `lorrax gw` on a square number of GPUs with one MPI rank per device ($P = 1, 4, 9, 16, \dots$). Large tensors ($\zeta$, $V_\bq$, $W$) stream one $\bq$ at a time across the mesh ($N_q^0$ workspace floor, ~1 GiB inner tiles and 256 MiB strips per rank) with automatic three-tier GPU → host RAM → scratch spill and automatic local-vs-distributed dense linear algebra ([Running on clusters](../../using/clusters.md#workspace-heuristics)).

Native FFI libraries and collective parallel HDF5 initialize before `WFN.h5` is read ([Installation](../../using/installation.md#ffi)). Keep `<run>/tmp` on a striped scratch filesystem (e.g., symlink `tmp` to `$PSCRATCH`), because collective HDF5 writes on unstriped CFS or DVS fail preflight at startup. On one Perlmutter GPU node:

```bash
module load lorrax/1.0    # or: source $SCRATCH/lorrax/lorrax-env.sh
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```
