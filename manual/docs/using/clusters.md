# Running on clusters

Perlmutter Slurm template, GPU sizing, three-tier memory streaming, and measured runtimes.
{: .page-summary }

## Perlmutter batch script {: #rules }

```bash
#!/bin/bash
#SBATCH -A <project>_g
#SBATCH -C 'gpu&hbm80g'      # or 'gpu&hbm40g'; never mix 40/80 GB nodes
#SBATCH -q regular
#SBATCH -N 1                 # 1, 4, 9, 16 nodes -> P = 4, 16, 36, 64 GPUs
#SBATCH -t 01:00:00
#SBATCH -J lorrax_gw
#SBATCH -o slurm-%j.out

module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax

srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

Launch one MPI rank per GPU on a **square number of GPUs** ($P = 1, 4, 9, 16, 25, 36, \dots$, i.e. 1, 4, 9, 16 four-GPU nodes); non-square counts halt at startup.

## How many GPUs do I need? {: #workspace-heuristics }

`lorrax gw` is the most memory-intensive step in LORRAX—any GPU allocation that fits your GW calculation can generally run the rest of the workflow (`bands`, `downfold`, `bse`, `exciton-bands`) as well.

The calculation memory bottleneck is inverting $\varepsilon_{\bq}(\omega) = I - V_{\bq}\chi^0_{\bq}(\omega)$ for a single $(\bq, \omega)$, which distributes $N_\mu \times N_\mu$ `complex128` matrices ($16 N_\mu^2$ bytes each, or $16 N_\mu^2 / P$ per GPU) across all $P$ GPUs. At the default `eqp_tolerance = 5.0` meV, expect $N_\mu \approx 5 N_b$ (scalar) or $\sim 3 N_b$ (spinor SOC).

<span id="linalg"></span>The solve requires roughly 4–5 copies of a single $\varepsilon_{\bq}(\omega)$ matrix in aggregate GPU memory for GN-PPM (3–4 copies for the distributed inversion plus workspace), with dense linear algebra routed automatically from live device headroom. The pole fit of full-frequency `"tangential"` peaks much higher, because it solves an eigenproblem on $2$–$3\,N_\mu$ kept directions: about 35 copies at $N_\mu = 14{,}000$, twice as many in cells of a few thousand points.

Because workspace memory scales as $N_q^0$, you can run as many $\bq$-points as you want once a single $\varepsilon_{\bq}(\omega)$ solve fits on your GPUs.

Approximate single-node (4-GPU) maximum band counts at `eqp_tolerance = 5.0` meV:

| Perlmutter node (4 GPUs) | GN-PPM max bands | Full-frequency `"tangential"` max bands |
|---|---:|---:|
| **40 GB / GPU** (160 GB total) | **~10,000** spinor (~7,000 scalar) | **~5,000** spinor (~3,000 scalar) |
| **80 GB / GPU** (320 GB total) | **~15,000** spinor (~11,000 scalar) | **~7,000** spinor (~4,000 scalar) |

Depending on memory pressure, LORRAX automatically selects among three pathways to distribute intermediates with bit-exact energies ($\max |\Delta E_{\mathrm{QP}}| = 0.0\;\text{eV}$):

- **Tier 1:** all intermediates stay on GPU HBM.
- **Tier 2:** large intermediates spill to host CPU RAM.
- **Tier 3:** large intermediates are read from local scratch disk.

Measured warm GN-PPM scaling across forced tiers on Perlmutter (1N × 4 × A100-40GB; AFM2 NiO, 4×4×4 $\bk$-grid, 800 bands, $N_\mu = 2116$):

| Residency tier | Wall time | Peak HBM / GPU | Relative |
|---|---:|---:|---:|
| Tier 1 (GPU-resident) | 72.9 s | 14.8 GB | 1.00× |
| Tier 2 (Host-staged, capped 4.5 GB) | 107.7 s | 5.1 GB | 1.48× |
| Tier 3 (Disk-spilled, capped 4.5 GB) | 178.9 s | 5.1 GB | 2.45× |

### BSE memory and downfolding {: #bse-memory }

Unlike GW ($N_q^0$ streaming), `lorrax bse` keeps real `float64` $W_\bR$ GPU-resident across the full BSE mesh at **$8 N_k N_\mu^2 / P$ bytes/GPU** (coarse BSE IFFT peaks at $5\times$; `kgrid_fine` builds $W_\bR$ via a $\le 1\;\text{GiB}$ tiled scan at $1\times$ fine + $2\times$ coarse), plus Davidson subspace vectors ($32\, m_{\max}\, n_v n_c N_k s / P$). Running [`lorrax downfold`](../utilities/downfold.md) is **not required, but is strongly recommended** to save BSE memory—especially on very dense fine $\bk$-grids—cutting $W_\bR$ memory and matvec cost by **$(N_\mu / N_{\mu_S})^2$** (typically $10\text{–}50\times$). See [BSE memory sizing](../drivers/bse/index.md#memory) for full formulas and a concrete example.

## Perlmutter production runtimes {: #examples }

Measured $G_0W_0$ and BSE wall times and per-GPU HBM peaks on NERSC Perlmutter:

| System | Grid, bands, $N_\mu$ | Method | Resources | Wall time | Peak HBM / GPU |
|---|---|---|---|---:|---:|
| Monolayer MoS₂ (3 at, SOC) | 6×6×1, 600 b, $N_\mu = 1{,}145$ (+ 30² BSE) | Tangential + downfolded BSE | 4×A100-80G | 109 s GW · 54 s BSE | 7.5 / 3.2 GB |
| AFM2 NiO (4 at, SOC) | 4×4×4, 800 b, $N_\mu = 2{,}116$ | GN-PPM | 4×A100-40G | 73 s | 14.8 GB |
| bcc Fe metal (SOC) | 20×20×20 (8,000 $\bk$), 120 b, $N_\mu = 1{,}198$ | Tangential full-freq | 16×A100-40G | 15.9 min | 5.9 GB |
| 8×8 MoS₂ (192 at, 1.16 TB WFN) | 3×3×1, 20,032 b, $N_\mu = 60{,}000$ (+ 20² BSE, 128v×128c) | GN-PPM + downfolded BSE | 16×A100-80G | 95 min GW · 11 min BSE | 52.4 GB (GW) |

## Frontier and TACC {: #other-clusters }

**Slightly more testing is needed before this is available.**

- **OLCF Frontier** (8 MI250X GCDs/node): source `config/frontier/gpu_env.sh` and launch on square GCD meshes with `--gpus-per-task=1`: `srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-task=1 lorrax gw` (or `-N 2 -n 16`).
- **TACC Frontera** (CPU-only): submit `config/frontera/templates/gw_dev.sbatch` with `LORRAX_ROOT`, `LORRAX_RUN_DIR`, and `LORRAX_INPUT` set ([Installation](installation.md#frontera)).
