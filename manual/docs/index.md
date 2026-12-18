# LORRAX

`LORRAX` Low-scaling real-space, real-axis GW and BSE package for multi-GPU clusters.
{: .page-summary }

<div class="workflow-map" data-driver="all" data-page="home"></div>

LORRAX computes quasiparticle energies ($G_0W_0$, QSGW, and vertex-corrected $W$), band structures, optical absorption spectra, and finite-$\bQ$ exciton dispersions from a **single coarse Quantum ESPRESSO `WFN.h5`**—no shifted, fine-grid, or $\bk$-path DFT runs required. Two-particle operators compress onto a compact real-space ISDF basis while $\Sigma(\omega)$ is evaluated directly on the real axis without analytic continuation, driven across multi-GPU clusters by one `lorrax.in` file ([GPU sizing](using/clusters.md#workspace-heuristics)).
{: .lead }

## Workflow {: #chain }

<div class="stages" markdown>

1. **[`lorrax qe2wfn`](utilities/qe2wfn.md)** — Faster, simpler alternative to `pw2bgw.x` + `wfn2hdf.x`; converts QE `prefix.save/` to `WFN.h5` and `data-file-schema.xml` (login node).
2. **[`lorrax gw`](drivers/gw/index.md)** — Auto-builds `interp_points.dat` and `onebody.h5` (`restart = "do_preprocessing"`), then computes $V_\bq$, $W_\bq$, $\Sigma(\omega)$, and QP states (`eqp0.dat`, `eqp1.dat`, `sigma_mnk.h5`, `tmp/interactions.h5`).
3. **[`lorrax bands`](utilities/bands.md)** — Interpolates DFT or GW bands (including rotated QSGW states) via the H-transform.
4. **[`lorrax downfold`](utilities/downfold.md)** — Compresses static $V_\bq$ and $W_\bq(0)$ from the large GW basis onto the smaller BSE band window so large fine-grid BSEs run with low memory (`downfold/tmp/interactions.h5`, `downfold/lorrax.in`).
5. **[`lorrax bse`](drivers/bse/index.md) & [`lorrax exciton-bands`](drivers/exciton-bands/index.md)** — Solve matrix-free BSE for optical spectra and finite-$\bQ$ dispersion from `tmp/interactions.h5`, interpolating orbitals and range-split $W(0)$ in memory.

</div>

For BerkeleyGW export (`epsmat.h5`, `bsemat.h5`), set `[gw] write_zeta = true` and run [`lorrax epsmat` / `bsemat`](drivers/berkeleygw-export.md). For measured Perlmutter $G_0W_0$ and BSE runtimes across system sizes, see [Running on clusters](using/clusters.md#examples).

## Where to start {: #start }

- [Quickstart](using/quickstart.md) — Perlmutter module load, `srun` launch, minimal deck, and memory sizing.
- [For BerkeleyGW users](using/berkeleygw-users.md) — shifts, `.inp` → `lorrax.in` mappings, and parity checks.
- [MoS₂ with spin–orbit coupling](tutorials/mos2-soc.md) — worked relativistic GW, BSE, and exciton-band tutorial.
- [Installation](using/installation.md) and [Running on clusters](using/clusters.md) — builds, Slurm scripts, and GPU sizing.
