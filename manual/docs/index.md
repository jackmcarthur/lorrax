# LORRAX

`LORRAX` Low-scaling real-space, real-axis GW and BSE package for multi-GPU clusters.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="deps"></div>

LORRAX computes quasiparticle energies $E^{\mathrm{QP}}_{n\bk}$ ($G_0W_0$, QSGW, $W_{\mathrm{BSE}}$), band structures, optical spectra, and finite-$\bQ$ exciton dispersions from a **single coarse Quantum ESPRESSO `WFN.h5`**—no fine-grid, shifted-grid, or $\bk$-path wavefunctions are needed. Two-particle operators compress via interpolative separable density fitting (ISDF) onto $N_\mu$ orbit-closed real-space points, while $\Sigma(\omega)$ is evaluated directly on the real axis from real-time Green's functions without analytic continuation. One TOML deck (`lorrax.in`) and `lorrax <subcommand>` CLI run JAX on a square number of GPUs ($P = 1, 4, 9, 16, \dots$; one MPI rank/GPU). Dielectric inversion distributes $N_\mu \times N_\mu$ `complex128` matrices ($16 N_\mu^2$ bytes; $N_\mu \approx 5 N_b$ scalar or $\sim 3 N_b$ SOC at 5 meV) across $P$ GPUs, while automatic GPU → host → disk streaming keeps device memory scaling as $N_q^0$.
{: .lead }

## Workflow {: #chain }

<div class="stages" markdown>

1. **[`lorrax qe2wfn`](utilities/qe2wfn.md)** — Converts QE `prefix.save/` to `WFN.h5` and `data-file-schema.xml` (login node).
2. **[`lorrax gw`](drivers/gw/index.md)** — Auto-builds `interp_points.dat` and `onebody.h5` (`restart = "do_preprocessing"`), then computes $V_\bq$, $W_\bq$, $\Sigma(\omega)$, and QP states (`eqp0.dat`, `eqp1.dat`, `sigma_mnk.h5`, `tmp/interactions.h5`).
3. **[`lorrax bands`](utilities/htransform.md)** — Interpolates DFT or GW bands (including rotated QSGW states) via the H-transform.
4. **[`lorrax downfold`](utilities/downfold.md)** — Compresses static $V_\bq$ and $W_\bq(0)$ from the large GW basis onto the smaller BSE band window so large fine-grid BSEs run with low memory (`downfold/tmp/interactions.h5`, `downfold/lorrax.in`).
5. **[`lorrax bse`](drivers/bse/index.md) & [`lorrax exciton-bands`](drivers/exciton-bands/index.md)** — Solve matrix-free BSE for optical spectra and finite-$\bQ$ dispersion from `tmp/interactions.h5`, interpolating orbitals and range-split $W(0)$ in memory.

</div>

For BerkeleyGW export (`epsmat.h5`, `bsemat.h5`), set `[gw] write_zeta = true` and run [`lorrax epsmat` / `bsemat`](drivers/berkeleygw-export.md).

## Measured Perlmutter throughput {: #benchmarks }

| System | Scale | 4 nodes (16×A100) |
|---|---|---|
| 48-atom 4×4 MoS₂ | 1,264 bands, 11,280 ISDF points, 3×3×1 | **62 s** GN-PPM · **5.5 min** full-frequency tangential |
| 192-atom 8×8 MoS₂ | 20,032 bands, 1.16 TB `WFN.h5`, 60,000 ISDF points, 3×3×1 | **95 min** GN-PPM (A100-80GB, 52.4 GB/GPU) |
| Ferromagnetic bcc Fe (SOC metal) | 20×20×20 (8,000 $\bk$), tangential | **15.9 min** (A100-40GB) |

## Where to start {: #start }

- [Quickstart](using/quickstart.md) — Perlmutter module load, `srun` launch, minimal deck, and memory sizing.
- [For BerkeleyGW users](using/berkeleygw-users.md) — shifts, `.inp` → `lorrax.in` mappings, and parity checks.
- [MoS₂ with spin–orbit coupling](tutorials/mos2-soc.md) — worked relativistic GW, BSE, and exciton-band tutorial.
- [Installation](using/installation.md), [Clusters](using/clusters.md), and [Required DFT inputs](using/inputs-from-dft.md).
