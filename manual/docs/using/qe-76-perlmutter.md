# Quantum ESPRESSO 7.6 GPU on Perlmutter

Optional Perlmutter GPU build of Quantum ESPRESSO 7.6 (`louiegroup_qe7.6_env`, `m4598`) with `cuSOLVERMp` large-band NSCF, GPU exact-exchange fixes, and the noncollinear SOC GGA fix.
{: .page-summary }

Standard Quantum ESPRESSO workflows work perfectly well with LORRAX. For Perlmutter GPU users (`m4598`), we also provide an improved GPU module (`louiegroup_qe7.6_env`) that uses NVIDIA `cuSOLVERMp` routines to accelerate large-band NSCF calculations, fixes several GPU exact-exchange (EXX) bottlenecks and bugs, and repairs QE's noncollinear SOC GGA bug. Because LORRAX recommends exact bands with `band_extrapolation = true` rather than stochastic pseudobands ([For BerkeleyGW users](berkeleygw-users.md#concepts)), fast large-band NSCF is especially valuable on large supercells.

After `pw.x`, use [`lorrax qe2wfn`](../utilities/qe2wfn.md) instead of `pw2bgw.x`: it converts QE wavefunctions much faster and stripes the resulting `WFN.h5` cleanly for parallel GW I/O.

## Measured Perlmutter speedups {: #benchmarks }

Compared against stock Quantum ESPRESSO 7.6 GPU on NERSC Perlmutter (particularly large-band NSCF and hybrid exact-exchange workloads):

| Workload | Stock QE 7.6 GPU | `louiegroup_qe7.6_env` | Speedup |
|---|---:|---:|---:|
| **Si₈ NSCF** (`nbnd = 2,000`, 1 GPU node) | `102.3 s` (`david` + ScaLAPACK) | **`24.1 s`** (`paro` + `cuSOLVERMp` + `PW_INIT`) | **`4.25×`** |
| **NiO AFM-II SOC HSE06 NSCF** (`nbnd = 1,200`, 1 GPU node) | `388.2 s` (`vexx`: `332.9 s`) | **`45.1 s`** (`vexx`: **`6.4 s`**) | **`8.6×` total — `52×` faster exact exchange** |
| **NiO AFM-II SOC HSE06 SCF** (`nbnd = 48`, 1 GPU node) | `147.1–205+ s` | **`124.1 s`** | **`1.2–1.7×`** |
| **MoS₂ 8×8 NSCF** (`nbnd = 20,100`, 4 GPU nodes, 80 GB) | OOM / 2 GiB `davcio` crash (`500+ s`/diag) | **`~20 min/kpt`** (`21–29 s`/diag `cuSOLVERMp` + `StreamWFC`) | **Enables run (`~15–20×` diag)** |

## Boilerplate run script {: #boilerplate }

Loading `louiegroup_qe7.6_env` automatically loads `PrgEnv-nvidia`, `cray-hdf5-parallel`, `cray-fftw`, and `nccl`, adds `pw.x`, `pw2bgw.x`, `pp.x`, `bands.x`, and `projwfc.x` to `PATH`, exports `LIBSCI_OPT_PZHEEVD=0`, and sets `OMP_NUM_THREADS=16`.

For standard PBE / PBE+SOC SCF, relaxations, and moderate NSCF (`nbnd <= 1,500`), this boilerplate Slurm script is all you need:

```bash
#!/bin/bash
#SBATCH -A m4598_g          # replace with your GPU account
#SBATCH -C gpu&hbm80g       # or -C gpu for standard 40 GB A100 nodes
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 01:00:00

module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load louiegroup_qe7.6_env

# Parallelize over k-points first (-nk up to N_k)
srun -n 4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
  pw.x -nk 4 -in scf.in > scf.out
```

Keep `--gpu-bind=none`: QE's NVHPC runtime assigns one GPU per local rank internally while leaving all four GPUs visible to NCCL when `-ndiag > 1`. For LORRAX inputs, always use standard unshifted `K_POINTS automatic` with symmetries on (no `nosym` or `noinv`), then convert `*.save/` with [`lorrax qe2wfn`](../utilities/qe2wfn.md). Ready-to-copy templates also sit in `/global/cfs/cdirs/m4598/jackm/software/qe-7.6-gpu/examples/`.

## Large-band NSCF (`ParO` + `cuSOLVERMp`) {: #large-nscf }

**When to use:** Recommended above `nbnd = 2,000` and **necessary for extra-large GW/BSE supercells** (`5,000–25,000` bands), where stock Davidson + ScaLAPACK runs out of GPU/host memory, stalls on dense eigensolves, or hits QE's 2 GiB `davcio` record limit. Applies to **non-hybrid, norm-conserving NSCF** runs (use `-C gpu&hbm80g` above `~5,000` bands).

Switch `diagonalization = 'paro'` in `nscf.in` and leave a short `max_seconds` cushion for clean per-$\bk$ restarts:

```fortran
&CONTROL
  calculation = 'nscf'
  outdir      = './out'
  disk_io     = 'low'
  max_seconds = 6600             ! ~10 min below walltime for clean per-k restart
/
&ELECTRONS
  diagonalization = 'paro'       ! replaces Davidson for large band counts
  conv_thr        = 1.0d-10
  diago_full_acc  = .true.       ! converge empty bands to diago_thr_init too (otherwise stopped at 1e-5)
  diago_thr_init  = 1.0d-6       ! eigenvalue threshold for all bands (use 1.0d-7 if tighter wanted)
/
```

Setting `diago_full_acc = .true.` together with `diago_thr_init = 1.0d-6` (or `1.0d-7`) forces occupied and unoccupied states alike to that threshold—tighter than QE's default `1e-5` empty-state floor, without wasting `ParO` iterations driving 20,000 empty bands down to `~1e-13`.

Add the `ParO` + multi-GPU `cuSOLVERMp` + streaming HDF5 exports to your Slurm script, stripe `outdir` on `$PSCRATCH` *before* writing `wfc*.hdf5`, and set `-ndiag` to a perfect square (`4` on 1 node, `16` on 4 nodes):

```bash
export QE_USE_CUSOLVERMP=1       # multi-GPU eigensolver over NCCL (-ndiag >= 4, N >= 256)
export QE_STREAM_WFC_HDF5=1      # writes wfc<ik>.hdf5 per k-pt (safe restart_mode='restart')
export QE_PW_INIT=1              # PW + atomic-tail starting guess (NC pseudos, nbnd >> natomwfc)
export QE_SKIP_INIT_ROT=1        # skips redundant initial rotation before ParO
export QE_PARO_EXTRA=0.35        # drop to 0.25 for 15,000-25,000 bands on 80 GB GPUs
export QE_PARO_CAP_NEXTRA=1      # caps extra workspace in late ParO iterations

mkdir -p ./out && lfs setstripe -c 16 -S 4M ./out   # -c 32 -S 8M for > 50 GB/kpt
srun -n 16 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
  pw.x -nk 1 -ndiag 16 -in nscf.in > nscf.out
```

With `QE_STREAM_WFC_HDF5=1`, each completed $\bk$-point is streamed straight to `prefix.save/wfc<ik>.hdf5`, avoiding host-RAM accumulation and letting timed-out jobs resume at the next $\bk$-point via `restart_mode = 'restart'`. If NCCL ever stalls on a node, swap `QE_USE_CUSOLVERMP=1` for `QE_USE_ELPA=1 QE_ELPA_GPU=1 QE_ELPA_SOLVER=1 QE_ELPA_NB=128`.

## Exact exchange / Hybrid DFT (HSE06, PBE0) {: #exx }

**When to use:** Any GPU hybrid SCF or high-band hybrid NSCF (see also the [HSE06 → LORRAX GW example](../tutorials/recipes.md#hse06)).

Keep `diagonalization = 'david'` (do not use `'paro'` or `'cg'` for GPU ACE), match `K_POINTS` and `nqx*` between SCF and NSCF so ACE projectors stay aligned, keep the cell compact (avoid excess vacuum), and lower `ecutfock` to `1.5–2× ecutwfc` once converged:

```fortran
&SYSTEM
  input_dft = 'HSE'              ! or 'PBE0'
  nqx1 = 4, nqx2 = 4, nqx3 = 4   ! match K_POINTS between SCF and NSCF
  ecutfock = 180.0               ! 1.5-2x ecutwfc once converged
  exxdiv_treatment = 'gygi-baldereschi'
  x_gamma_extrapolation = .true.
/
&ELECTRONS
  diagonalization = 'david'      ! always Davidson for GPU ACE
  conv_thr        = 1.0d-10
  diago_full_acc  = .true.       ! in nscf.in, keep ~10% spare bands above GW number_bands
/
```

Parallelize over $\bk$-points first (`-nk` = GPUs), keep `-nb 1` (default), and enable the batched/fused `vexx` path:

```bash
export EXX_BLOCK_MB=128          # batched cuFFT pair-density slab (64-256 MB/GPU)
export EXX_FUSE=1                # fused real-space accumulation in vexx

srun -n 4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
  pw.x -nk 4 -in scf_hse.in > scf_hse.out
```

On insulators (`occupations = 'fixed'`) with `-nb 1`, occupied-only `exxbuff` buffering turns on **automatically**—cutting hybrid NSCF HBM and `vexx` time by roughly `nbnd / nocc`—and disables itself automatically on metals, smearing, or `-nb > 1` (opt out with `QE_EXX_OCC_ONLY=0`). Do not set `QE_STREAM_WFC_HDF5=1` on hybrid runs (ignored by a safety gate).

## Caveats and always-on fixes {: #fixes }

- **`K_POINTS gamma` on GPU:** Always pass `-ndiag 1` for $\Gamma$-only GPU runs (upstream QE 7.6 has a stock GPU bug in `protate_wfc_gamma` for `-ndiag > 1`). Explicit $\bk$-point grids work cleanly with `-ndiag 4` or `-ndiag 16`.
- **Noncollinear SOC GGA fix (always on):** Whenever `lspinorb = .true.`, this build replaces stock QE's fixed-axis collinear GGA shortcut with the general noncollinear GGA path (`1.1–1.6 meV/cell` shift even in the collinear limit; opt out with `QE_SOC_GENERAL_GGA=0` only when reproducing stock QE).
- **Other fixes always active:** Fix F9 degenerate $\bG$-shell remapping in `read_rhog` (`from_scratch` `nscf` after `scf`), Cray LibSci OpenMP ABI and `LIBSCI_OPT_PZHEEVD=0` deadlock fixes, and GPU EXX fixes (`exxinit_gpu` noncollinear D2H hoist, $O(N)$ `egrp_pairs`, per-$\bk$ ACE `xi_d` cache, `aceinit0` host-RAM fix).
