# Running on clusters

Perlmutter Slurm templates, square processor-grid rules, $O(N_q^0)$ three-tier memory scaling, and measured production runtimes.
{: .page-summary }

## Perlmutter batch script {: #rules }

Submit production GPU jobs from `$PSCRATCH` with a single `srun` command:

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
module load lorrax/1.0

srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

Four rules govern every Perlmutter launch:

- **Square processor grid:** Launch one MPI rank per GPU on a square mesh, $P = p^2 \in \{1, 4, 9, 16, 25, 36, \dots\}$ ($1, 4, 9, 16$ four-GPU nodes); non-square counts (2, 3, 8 nodes) halt at startup.
- **No wrapper boilerplate:** `lorrax` binds one GPU per rank, trims CPU affinity to physical cores, and sets `MPICH_GPU_SUPPORT_ENABLED=0`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS=1`, and `CUDA_CACHE_PATH` automatically. Loading `lorrax/1.0` also exports `SLURM_NETWORK=no_vni` for multi-node steps.
- **Never pass `--gpus-per-task=1` on Perlmutter:** Per-task GPU isolation masks peer GPUs and breaks intra-node NCCL (`invalid device ordinal`). Always pass `--gpus-per-node=4` and pin `-C 'gpu&hbm80g'` or `'gpu&hbm40g'` so 40 GB and 80 GB nodes never mix.
- **Run on `$PSCRATCH`, never CFS:** Keep working directories and `tmp/` on striped Lustre `$PSCRATCH`. Collective MPI-IO onto CFS hits DVS and stalls or stops at startup.

## GPU memory sizing and three-tier residency {: #workspace-heuristics }

Inverting $\varepsilon_{\bq}$ distributes $N_\mu \times N_\mu$ `complex128` matrices ($16 N_\mu^2$ bytes each) across all $P$ GPUs; at `p_tolerance = 5.0` meV, expect $N_\mu \approx 5 N_b$ (scalar) or $\sim 3 N_b$ (two-component SOC). <span id="linalg"></span>From live headroom (~31.6 GB usable on A100-40GB, ~66.4 GB on A100-80GB; leave `[expert] memory_per_device_gb = 0`), LORRAX routes dense linear algebra automatically between local solves and 1-$\bq$ distributed cuSOLVERMp, ELPA, or ScaLAPACK.

Size $P$ so aggregate HBM holds a few $N_\mu \times N_\mu$ matrices ($16 N_\mu^2 / P$ per rank). Crucially, workspace memory scales as **$O(N_q^0)$**, independent of the $\bq$-grid: LORRAX streams $\bq$-indexed intermediates across **Tier 1 (GPU HBM) → Tier 2 (host RAM) → Tier 3 (unlinked rank-local scratch disk)** with zero flags and bit-exact energies ($\max |\Delta E_{\mathrm{QP}}| = 0.0\;\text{eV}$). Extra HBM buys speed, not feasibility. (Debug overrides: [`LORRAX_TIER_PIN`](environment.md#lorrax_tier_pin), [`LORRAX_DISK_Q_SPILL`](environment.md#lorrax_disk_q_spill), [`LORRAX_DISK_POLES`](environment.md#lorrax_disk_poles).)

Measured warm GN-PPM scaling across forced tiers on Perlmutter (1N × 4 × A100-40GB; AFM2 NiO, 4×4×4 $\bk$-grid, 800 bands, 2,116 points):

| Residency tier | Wall time | Peak HBM / GPU | Relative |
|---|---:|---:|---:|
| Tier 1 (GPU-resident) | 72.9 s | 14.8 GB | 1.00× |
| Tier 2 (Host-staged, capped 4.5 GB) | 107.7 s | 5.1 GB | 1.48× |
| Tier 3 (Disk-spilled, capped 4.5 GB) | 178.9 s | 5.1 GB | 2.45× |

## Perlmutter production runtimes {: #examples }

Measured $G_0W_0$ wall times and per-GPU HBM peaks on NERSC Perlmutter:

| System | Grid, bands, $N_\mu$ | Method | Resources | Wall time | Peak HBM / GPU |
|---|---|---|---|---:|---:|
| Monolayer MoS₂ (3 at, SOC) | 6×6×1, 600 b, 1,145 pts (+ 30² BSE) | Tangential + downfolded BSE | 4×A100-80G | 109 s GW · 54 s BSE | 7.5 / 3.2 GB |
| AFM2 NiO (4 at, SOC) | 4×4×4, 800 b, 2,116 pts | GN-PPM | 4×A100-40G | 73 s | 14.8 GB |
| 4×4 MoS₂ (48 at) | 3×3×1, 1,264 b, 11,280 pts | GN-PPM | 16×A100-80G | 62 s warm | 16.2 GB |
| 4×4 MoS₂ (48 at) | 3×3×1, 1,264 b, 11,280 pts | GN-PPM | 4×A100-80G | 171 s | 32.1 GB |
| 4×4 MoS₂ (48 at) | 3×3×1, 1,264 b, 11,280 pts | Tangential full-freq | 16×A100 | 5.5 min | 22.4 GB |
| bcc Fe metal (SOC) | 20×20×20 (8,000 $\bk$), 120 b, 1,198 pts | Tangential full-freq | 16×A100-40G | 15.9 min | 5.9 GB |
| 8×8 MoS₂ (192 at, 1.16 TB WFN) | 3×3×1, 20,032 b, 60,000 pts | GN-PPM | 16×A100-80G | 95 min | 52.4 GB |

## Frontier and TACC {: #other-clusters }

- **OLCF Frontier** (8 MI250X GCDs/node): source `config/frontier/gpu_env.sh` and launch on square GCD meshes with `--gpus-per-task=1` (the inverse of Perlmutter): `srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-task=1 lorrax gw` (or `-N 2 -n 16`). RCCL, OFI, ELPA, and `$SCRATCH` resolve automatically.
- **TACC Frontera** (CPU-only): submit `config/frontera/templates/gw_dev.sbatch` with `LORRAX_ROOT`, `LORRAX_RUN_DIR`, and `LORRAX_INPUT` set ([Installation](installation.md#frontera)).
