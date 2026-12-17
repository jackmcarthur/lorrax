# Unified Quantum ESPRESSO 7.6 GPU on Perlmutter

Shared Louie-group GPU build of Quantum ESPRESSO 7.6 (`louiegroup_qe7.6_env`) on NERSC Perlmutter (`m4598`) with accelerated exact exchange, large-band `ParO` + `cuSOLVERMp` NSCF, and the noncollinear SOC GGA fix.
{: .page-summary }

## Loading the module {: #load }

On NERSC Perlmutter (`m4598` access), load the shared build directly—no compilation or environment boilerplate required:

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load louiegroup_qe7.6_env
```

Loading `louiegroup_qe7.6_env` loads `PrgEnv-nvidia`, `cray-hdf5-parallel/1.14.3.7`, `cray-fftw`, and `nccl/2.29.2-cu13`, adds `pw.x`, `pw2bgw.x`, `pp.x`, `bands.x`, and `projwfc.x` to `PATH`, exports `LIBSCI_OPT_PZHEEVD=0` (avoiding Cray LibSci `pzheevd` deadlocks), and configures OpenMP (`OMP_NUM_THREADS=16`, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`).

Ready-to-run Perlmutter Slurm templates sit in `/global/cfs/cdirs/m4598/jackm/software/qe-7.6-gpu/examples/`:

| Script | Workload |
|---|---|
| `run_pbe_soc_gpu.slurm` | Standard PBE / PBE+SOC SCF, relax, and moderate NSCF |
| `run_large_nscf_paro_gpu.slurm` | Large-band GW/BSE NSCF (`ParO` + `cuSOLVERMp` + `QE_STREAM_WFC_HDF5=1` + Lustre striping) |
| `run_hse06_exx_gpu.slurm` | Hybrid DFT (HSE06 / PBE0) GPU SCF & NSCF (`EXX_BLOCK_MB=128 EXX_FUSE=1`) |

## Verified Perlmutter speedups (A100 GPUs) {: #benchmarks }

Measured before and after against stock Quantum ESPRESSO 7.6 GPU on NERSC Perlmutter A100 nodes:

| Workload | Stock QE 7.6 GPU | Unified QE 7.6 (`louiegroup_qe7.6_env`) | Speedup |
|---|---:|---:|---:|
| **Si₈ 50 Ry NSCF** (`nbnd = 2,000`, 1 node / 4×A100) | `102.3 s` (`david` + ScaLAPACK) | **`24.1 s`** (`paro` + `cuSOLVERMp` + `PW_INIT`) | **`4.25×`** |
| **NiO AFM-II SOC HSE06 NSCF** (`nbnd = 1,200`, 1 node / 4×A100) | `388.2 s` (`vexx`: `332.9 s`) | **`45.1 s`** (`vexx`: `6.4 s`, `EXX_BLOCK_MB=128 EXX_FUSE=1`) | **`8.61×`** (`52×` `vexx`) |
| **NiO AFM-II SOC HSE06 SCF** (`nbnd = 48`, 1 node / 4×A100) | `147.1–205+ s` | **`124.1 s`** (`EXX_BLOCK_MB=128 EXX_FUSE=1`) | **`1.2–1.7×`** |
| **MoS₂ 8×8 80 Ry NSCF** (`nbnd = 20,100`, 4 nodes / 16×A100-80G) | OOM / 2 GiB `davcio` crash (`500+ s`/diag) | **`~20 min/kpt`** (`21–29 s`/diag `cuSOLVERMp` + `StreamWFC`) | **Enables run (`~15–20×` diag)** |

## Bug fixes always active {: #fixes }

All four fixes below are **always on** by default (safe across SCF, relax, NSCF, and hybrid calculations):

- **Noncollinear GGA bug fix for spin–orbit coupling (`lspinorb = .true.`):** Stock QE takes a collinear fixed-axis GGA shortcut that breaks rotational invariance when spin–orbit coupling is enabled (causing a `1.1–1.6 meV/cell` discrepancy even in the collinear limit). This build switches to the general noncollinear GGA path automatically whenever `lspinorb = .true.` (opt out with `QE_SOC_GENERAL_GGA=0` if reproducing stock QE).
- **Degenerate $\bG$-shell remapping (`read_rhog` Fix F9):** Prevents silent $\bG$-shell scrambling when reading `charge-density` in `from_scratch` `nscf` runs after `scf`.
- **Cray LibSci OpenMP ABI & deadlock fixes:** Eliminates `zdotc_` Cholesky crashes and Cray LibSci `pzheevd` hangs (`LIBSCI_OPT_PZHEEVD=0`).
- **GPU exact-exchange (EXX) fixes:** Hoists noncollinear D2H copies out of `exxinit_gpu`, fixes an $O(N_b^3)$ pair-scan stall in `egrp_pairs`, caches ACE `xi_d` per $\bk$-point, fixes `aceinit0` `nks` host RAM blowup, and automatically caps `exxbuff` to occupied states on insulators with `-nb 1` (auto-disabled for metals, smearing, or `-nb > 1`; opt out with `QE_EXX_OCC_ONLY=0`).

## Opt-in acceleration flags {: #flags }

| Environment variable | Default | Recommended when applicable | Purpose |
|---|---:|---:|---|
| `QE_USE_CUSOLVERMP` | `0` | `1` (`ParO` / `david`, `-ndiag >= 4`, $N \ge 256$) | Multi-GPU `cuSOLVERMp` generalized eigensolver over NCCL |
| `QE_USE_ELPA` / `QE_ELPA_GPU` | `0` | `1` (alternative to `cuSOLVERMp`, no NCCL) | Multi-GPU GNU ELPA 2026.02.002 (`QE_ELPA_SOLVER=1`, `QE_ELPA_NB=128`) |
| `QE_STREAM_WFC_HDF5` | `0` | `1` (large non-hybrid NSCF / bands) | Streams each $\bk$-point directly to `wfc<ik>.hdf5` (safe per-$\bk$ restart; ignored on SCF/hybrid) |
| `QE_PW_INIT` | `0` | `1` (norm-conserving NSCF with `nbnd >> natomwfc`) | Lowest-KE plane-wave + orthonormal atomic high-$\bG$ starting guess |
| `QE_SKIP_INIT_ROT` | `0` | `1` (with `ParO` NC NSCF) | Skips redundant `init_wfc:wfcrot` before `ParO` |
| `QE_PARO_EXTRA` | `0.50` | `0.25` (15–25k bands) / `0.35` (2–10k bands) | `ParO` subspace expansion factor (reduces HBM) |
| `QE_PARO_CAP_NEXTRA` | `0` | `1` (large-band `ParO` NSCF) | Caps tail extra vectors in late `ParO` iterations |
| `EXX_BLOCK_MB` / `EXX_FUSE` | unset | `128` / `1` (HSE06 / PBE0 GPU) | Batched cuFFT + fused real-space accumulation in `vexx_bp_k_gpu` |

!!! note "`K_POINTS gamma` on GPU"
    Use `-ndiag 1` for $\Gamma$-only GPU runs (upstream QE 7.6 has a stock GPU bug in `protate_wfc_gamma` for `-ndiag > 1`). For all $\bk$-point grids, `-ndiag 4` or `-ndiag 16` with `QE_USE_CUSOLVERMP=1` (or `QE_USE_ELPA=1 QE_ELPA_GPU=1`) works seamlessly.

Install root: `/global/cfs/cdirs/m4598/jackm/software/qe-7.6-gpu` (unified patch and build recipe archived under `patches/`). Pair with [`lorrax qe2wfn`](../utilities/qe2wfn.md) and the [HSE06 recipe](../tutorials/recipes.md#hse06) for LORRAX GW–BSE runs.
