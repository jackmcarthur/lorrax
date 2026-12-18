# Quantum ESPRESSO 7.6 GPU on Perlmutter

Optional Perlmutter GPU build of Quantum ESPRESSO 7.6 (`louiegroup_qe7.6_env`, `m4598`) with `cuSOLVERMp` large-band NSCF, GPU exact-exchange fixes, and the noncollinear SOC GGA fix.
{: .page-summary }

Standard QE workflows for BGW work perfectly well with LORRAX. For Perlmutter GPU users (`m4598`), we also provide an improved GPU module (`louiegroup_qe7.6_env`) that uses NVIDIA `cuSOLVERMp` routines to accelerate large-band NSCF calculations, fixes several GPU exact-exchange (EXX) bottlenecks and bugs, and fixes a bug in QE's noncollinear SOC GGA path that caused very slow SCF convergence.

Because LORRAX recommends exact bands with `band_extrapolation = true` rather than stochastic pseudobands ([For BerkeleyGW users](berkeleygw-users.md#concepts)), fast large-band NSCF is especially valuable on large supercells. After `pw.x`, standard `pw2bgw.x` + `wfn2hdf.x` works as usual, or you can use the optional [`lorrax qe2wfn`](../utilities/qe2wfn.md) utility—a faster, simpler single-step alternative that converts `prefix.save/` directly to `WFN.h5` and automatically stripes `WFN.h5` for parallel GW I/O.

## Measured Perlmutter speedups {: #benchmarks }

Compared against stock Quantum ESPRESSO 7.6 GPU on NERSC Perlmutter (timings are per $\bk$-point; NiO runs a `2×2×2` grid across 4 $\bk$-pools, i.e. 1 $\bk$-point per GPU):

| Workload | Stock QE 7.6 GPU | `louiegroup_qe7.6_env` | Speedup |
|---|---:|---:|---:|
| **Si₈ NSCF** (`nbnd = 2,000`, 1 GPU node) | `102.3 s/kpt` (`david` + ScaLAPACK) | **`24.1 s/kpt`** (`paro` + `cuSOLVERMp` + `PW_INIT`) | **`4.25×`** |
| **NiO AFM-II SOC HSE06 NSCF** (`nbnd = 1,200`, 1 GPU node) | `388.2 s` (`vexx`: `332.9 s`) | **`45.1 s`** (`vexx`: **`6.4 s`**) | **`8.6×` total — `52×` faster exact exchange** |
| **NiO AFM-II SOC HSE06 SCF** (`nbnd = 48`, 1 GPU node) | `147.1–205+ s` | **`124.1 s`** | **`1.2–1.7×`** |
| **MoS₂ 8×8 supercell NSCF** (`nbnd = 20,100`, 4 GPU nodes, 80 GB) | OOM / 2 GiB `davcio` crash (`500+ s`/diag) | **`~20 min/kpt`** (`21–29 s`/diag `cuSOLVERMp` + `StreamWFC`) | **Enables run (`~15–20×` diag)** |

## Standard SCF and NSCF {: #boilerplate }

For standard semi-local SCF, relaxations, and NSCF runs, use the following script:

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

srun -n 4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
  pw.x -nk 4 -in scf.in > scf.out
```

Adjust `-nk` up to your IBZ $\bk$-point count and total GPU count (`-n`).

## Large-band NSCF (`ParO` + `cuSOLVERMp`) {: #large-nscf }

On small runs, NSCF is dominated by applying $H|\psi\rangle$ (FFTs), where Davidson is fastest. At large band counts, every band must be orthogonalized and diagonalized inside a dense subspace matrix—so Davidson's workspace of $2\text{–}4\times$ the number of requested bands blows up both GPU memory and the cubic dense eigensolve. **`ParO`** (`diagonalization = 'paro'`) is a low-memory alternative that caps the subspace at $1.25\text{–}1.35\times$ the number of requested bands: on small calculations it can take longer than Davidson, but at large band counts cutting the dense eigensolve cost delivers roughly a **2–4× overall speedup** (and fits far more bands in GPU memory) when paired with `cuSOLVERMp`.

Use the following `&ELECTRONS` card:

```fortran
&ELECTRONS
  diagonalization = 'paro'       ! low-memory alternative to Davidson
  conv_thr        = 1.0d-10
  diago_full_acc  = .true.       ! converge empty bands to diago_thr_init too (default stops at 1e-5)
  diago_thr_init  = 1.0d-6       ! eigenvalue threshold for all bands (use 1.0d-7 if tighter wanted)
/
```

Submit with the full Slurm script below:

```bash
#!/bin/bash
#SBATCH -A m4598_g          # replace with your GPU account
#SBATCH -C gpu&hbm80g       # 80 GB GPUs recommended for large supercells
#SBATCH -q regular
#SBATCH -N 4
#SBATCH -n 16
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 02:00:00

module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load louiegroup_qe7.6_env

export QE_USE_CUSOLVERMP=1       # multi-GPU eigensolver (-ndiag >= 4)
export QE_STREAM_WFC_HDF5=1      # writes wfc<ik>.hdf5 per k-pt (safe restart_mode='restart')
export QE_PW_INIT=1              # plane-wave + atomic-tail starting guess
export QE_SKIP_INIT_ROT=1        # skips redundant initial rotation before ParO
export QE_PARO_EXTRA=0.35        # drop to 0.25 if tight on GPU memory (15k-25k bands)
export QE_PARO_CAP_NEXTRA=1      # caps workspace growth in late ParO iterations

# Stripe QE's ./out on $PSCRATCH before writing large wfc*.hdf5 files
# (lorrax qe2wfn stripes the final WFN.h5 automatically)
mkdir -p ./out && lfs setstripe -c 16 -S 4M ./out

srun -n 16 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
  pw.x -nk 1 -ndiag 16 -in nscf.in > nscf.out
```

Adjusting for smaller or larger runs:

- **Keep `-c 32` unchanged** (CPU threads per GPU rank on Perlmutter).
- **Tune `-nk` ($\bk$-point pools):** increasing `-nk` (up to your IBZ $\bk$-point count) reduces communication but increases GPU memory requirements; keep **`-nk` × `-ndiag` = `-n`** (total GPUs).
- **Set `-ndiag` to a perfect square** (`4`, `16`, …)—the number of GPUs running each $\bk$-point's `cuSOLVERMp` dense eigensolve. On 4 nodes, prefer `-nk 4 -ndiag 4` whenever one $\bk$-point fits on 1 node (keeping the dense eigensolve inside fast intra-node NVLink) and drop to `-nk 1 -ndiag 16` only when one $\bk$-point needs all 4 nodes; on 1 node, use `-N 1`, `-n 4`, and `-nk 1 -ndiag 4`.
- **Tight on GPU memory (15k–25k bands):** lower `QE_PARO_EXTRA` to `0.25`. With `QE_STREAM_WFC_HDF5=1`, each completed $\bk$-point is flushed to `prefix.save/wfc<ik>.hdf5`, so timed-out jobs resume cleanly with `restart_mode = 'restart'`.

## Exact exchange / Hybrid DFT (HSE06, PBE0) {: #exx }

Applies to both hybrid SCF and NSCF (see also the [HSE06 → LORRAX GW example](../tutorials/recipes.md#hse06)). Add these flags to your `pw.x` input:

```fortran
&SYSTEM
  input_dft = 'HSE'              ! or 'PBE0'
  nqx1 = 4, nqx2 = 4, nqx3 = 4   ! match K_POINTS between SCF and NSCF
  ecutfock = 180.0               ! 1.5-2x ecutwfc once converged
  exxdiv_treatment = 'gygi-baldereschi'
  x_gamma_extrapolation = .true.
/
&ELECTRONS
  diagonalization = 'david'      ! always Davidson for hybrid ACE (not ParO)
  conv_thr        = 1.0d-10
  diago_full_acc  = .true.       ! in nscf.in, keep ~10% spare bands above GW number_bands
/
```

Add `EXX_BLOCK_MB=128` and `EXX_FUSE=1` to the standard script above (keeping `-nk` equal to your GPU count and `-nb 1`):

```bash
#!/bin/bash
#SBATCH -A m4598_g          # replace with your GPU account
#SBATCH -C gpu&hbm80g       # or -C gpu for 40 GB A100 nodes
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 01:00:00

module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load louiegroup_qe7.6_env

export EXX_BLOCK_MB=128          # batched cuFFT slab size per GPU
export EXX_FUSE=1                # fused real-space accumulation in vexx

srun -n 4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
  pw.x -nk 4 -in scf_hse.in > scf_hse.out
```

On insulators (`occupations = 'fixed'`) with `-nb 1`, occupied-only `exxbuff` buffering turns on automatically—cutting hybrid NSCF memory and `vexx` time by roughly `nbnd / nocc`—and disables itself automatically on metals or smeared runs. Do not set `QE_STREAM_WFC_HDF5=1` on hybrid jobs.

## QE settings for LORRAX {: #lorrax-qe }

- **Use `K_POINTS automatic` for SCF and NSCF (no `kgrid.x`):** Unlike BerkeleyGW, LORRAX uses full spatial and time-reversal symmetry natively. Using an unshifted `K_POINTS automatic` grid with symmetries on (never `nosym`, `noinv`, or `no_t_rev`) is faster—up to 2× fewer IBZ $\bk$-points—and avoids symmetry mismatches.
- **One coarse NSCF only:** No `WFNq`, `WFN_fi`, `vxc.dat`, `kih.dat`, or `RHO` runs are needed; keep $\ge 1$ spare band above LORRAX's `number_bands` so the cutoff never splits a degenerate multiplet.
- **Norm-conserving UPFs (e.g. PseudoDojo) + `data-file-schema.xml`:** Use norm-conserving UPF v2 pseudopotentials only (no USPP or PAW) and keep both the exact `*.upf` files (copies or symlinks) and `data-file-schema.xml` (copied automatically by optional `lorrax qe2wfn`, or copy/symlink it from `prefix.save/` when using `pw2bgw.x`) accessible to LORRAX.
- **Magnets and metals:** Run magnetic systems as noncollinear spinors (`noncolin = .true.`, since collinear `nspin = 2` is unsupported), and use Fermi–Dirac smearing (`smearing = 'fd'`) on metals.

## Caveats {: #fixes }

- **`K_POINTS gamma` on GPU:** Always pass `-ndiag 1` for $\Gamma$-only GPU runs (upstream QE 7.6 has a GPU bug in `protate_wfc_gamma` for `-ndiag > 1`). Explicit $\bk$-point grids work cleanly with `-ndiag 4` or `-ndiag 16`.
- **Noncollinear SOC GGA fix (always on):** Whenever `lspinorb = .true.`, this build replaces stock QE's fixed-axis collinear GGA shortcut with the general noncollinear GGA path (fixing slow SCF convergence and a `1.1–1.6 meV/cell` energy shift vs. stock QE).
- Ready-to-copy `.slurm` templates also sit in `/global/cfs/cdirs/m4598/jackm/software/qe-7.6-gpu/examples/`.
