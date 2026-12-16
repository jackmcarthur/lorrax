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
:   [`lorrax interp-points`](../../utilities/centroids.md) or inline `restart = "do_preprocessing"` (legacy `centroids_frac_*.txt` still read)

`onebody.h5` (`onebody_file`, auto-discovered)
:   [`lorrax onebody`](../../utilities/kin-ion.md) or inline `restart = "do_preprocessing"` — holds `/kin_ion`, `/dipole` (skipped when `head_correction = "off"`), `/parallel_transport` (Berry curvature for QSGW), and optional `/hall`. Legacy standalone `kin_ion.h5`, `dipole.h5`, and `parallel_transport.h5` remain readable.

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
| `tmp/interactions.h5` | `[gw] restart = "auto"`, `"do_preprocessing"`, or `true` (legacy `tmp/isdf_tensors_<N>.h5` also read). | WFN fingerprint, $N_\mu$, point hashes, `number_bands_chi`, `screened_coulomb_cutoff`, and parent $\bk$-rows. You may change `number_bands_sigma` or `ncond` without rebuilding $V_\bq$. | Stops on `restart = true`, rebuilds on `"auto"` / `"do_preprocessing"`. Static $W_0$ and head scalars refresh in place. |
| `tmp/zeta.h5` | Only written when `[gw] write_zeta = true` (default `false`); reused on fresh fits or strict restarts when committed and matching. | WFN path and byte size, band windows, cutoffs, FFT grid, `zeta_rcond`, point coordinates, and $N_\mu$. Device count is excluded, so a fit from one GPU count reuses on another. | Overwritten on a fresh provenance miss; backfilled without touching `W0_qmunu` on `restart = true` + `write_zeta = true`. |
| `tmp/mpa/<label>_tangential/` | A restart or QSGW map finds its committed `model.h5` or a matching response bank. | Map Hamiltonian, orbitals, energies, occupations, points, recipe, WFN, and $V_\bq$ digest. | A partial directory is rebuilt automatically; a complete mismatched directory is rebuilt or refuses under strict restart. |
| `tmp/sigma_checkpoint_oneshot*.h5` | Restart on a one-shot tangential run (`tmp/cd_checkpoint.h5` under `cd_checkpoint = "resume"`). | Identity hash of the $W$ digest, head, energies, options, bands, and evaluation range. | Deleted and recomputed. |
| `sc_seed/sc_checkpoint.h5` + `sc_seed/sigma_mnk.h5` | QSGW restart or warm seed pointing to `sc_seed/`. | Deck, WFN, band range, Anderson depth, and seed SHA-256. | Falls back to warm-seed start or refuses on WFN mismatch. |

By default `[gw] write_zeta = false` skips writing `tmp/zeta.h5` (saving ~0.4–5 TB on large grids): GW restarts, `lorrax downfold`, `lorrax bse` (including `kgrid_fine`), `lorrax exciton-bands` (all `--vq-mode` options), and TD-aGW read `tmp/interactions.h5` directly because Stage 1 embeds `W0_lr_bare`, the compact low-$\bG$ slab shells `zeta_vq_lr`, and fit metadata inside it. Enable `write_zeta = true` only for BerkeleyGW plane-wave exports (`lorrax epsmat`, `lorrax bsemat`), or backfill it cheaply afterward with `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"`.

## Runtime {: #runtime }

Launch `lorrax gw` on a square 2D GPU grid with one MPI rank per device ($P = 1, 4, 9, 16, \dots$). Large tensors such as $\zeta$, $V_\bq$, and $W$ stream one $\bq$ at a time across the mesh ($N_q^0$ workspace floor, tile-bounded to ~1 GiB inner tiles and 256 MiB strips per rank) with automatic three-tier GPU → host RAM → rank-local scratch spill and automatic local-vs-distributed dense linear algebra ([Running on clusters](../../using/clusters.md#workspace-heuristics)).

Both the native FFI libraries and collective parallel HDF5 initialize before `WFN.h5` is read ([Installation](../../using/installation.md#ffi)). Keep `<run>/tmp` on a striped scratch filesystem, for instance by symlinking `tmp` to `$PSCRATCH`, because writing collective HDF5 files onto unstriped CFS or DVS stops with an error at startup. On one Perlmutter GPU node, launch as:

```bash
module load lorrax    # or: source $SCRATCH/lorrax/lorrax-env.sh
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```
