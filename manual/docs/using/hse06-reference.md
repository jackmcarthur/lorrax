# HSE06 references with Quantum ESPRESSO

A Quantum ESPRESSO 7.5 exact-exchange patch that accelerates thousands-of-bands HSE06 NSCF runs on GPUs without altering band energies, plus how LORRAX handles HSE06 wavefunctions.
{: .page-summary }

## The patch {: #patch }

Download [`qe-7.5-exx-fixes.patch`](../assets/qe-patches/qe-7.5-exx-fixes.patch) and apply it at the root of the QE 7.5 source tree before running `configure`:

```bash
patch -p1 < qe-7.5-exx-fixes.patch
```

The patch modifies `PW/src/exx.f90` and `Modules/mp_exx.f90` (unofficial patch; not reviewed by QE developers) and preserves total and band energies ([Tests](#tests)). With $N_k$ k-points, $N_q$ exchange q-points, $N_b$ bands, and $N_v$ occupied bands:

| Change | Stock QE 7.5 | Patched QE 7.5 |
|---|---|---|
| Occupied-only exchange (`exxinit`, `init_index_over_band`) | Loops over all $N_b$ partner bands, multiplying empty partners by zero after the FFT: $2 N_k N_q N_b^2$ FFTs | Stops at the highest occupied band: $2 N_k N_q N_b N_v$ FFTs (major speedup when $N_b \gg N_v$) |
| Buffer copy (`exxinit`, noncollinear GPU) | Copies full exchange buffer GPU→host per band and $\bk+\bq$ | Single copy per call |
| Pair scan (`vexx_k_gpu`) | Host scans all $N_b^2$ pairs per band/q/7-band block ($\propto N_q N_v N_b^3$) | Pre-tabulates first/last partner once per call |
| Exchange blocks (`vexx_k_gpu`, optional) | Fixed 7-band blocks, ≤16 pair FFTs, one kernel per band | `EXX_BLOCK_MB` and `EXX_FUSE=1` enlarge blocks and fuse additions (18–25% faster; stock blocks if unset) |

## Build {: #build }

GPU build on Perlmutter (A100):

```bash
module load gpu PrgEnv-nvidia
module load nvidia/25.9 cudatoolkit/13.0 cray-fftw
./configure MPIF90=ftn F90=ftn CC=cc FC=ftn \
  --with-cuda=$CUDA_HOME --with-cuda-runtime=13.0 --with-cuda-cc=80 \
  --enable-openmp --with-scalapack=no \
  BLAS_LIBS=" " LAPACK_LIBS=" " FFT_LIBS="-L${FFTW_DIR} -lfftw3_omp -lfftw3"
```

Set `DFLAGS` and `IFLAGS` in `make.inc` (`configure` leaves FFT unselected under `PrgEnv-nvidia`), then run `make -j48 pw pp`:

```make
DFLAGS = -D__PGI -D__CUDA -D__FFTW3 -D__MPI -D__MPI_MODULE
IFLAGS = -I. -I$(TOPDIR)/include -I$(FFTW_INC)
```

Fetch `external/devxlib` and `external/mbd` at the commits in `external/submodule_commit_hash_records` (omitted from GitLab tag tarballs). SCF and NSCF must share the same HDF5 build setting so NSCF can read the SCF ACE projectors (`aceinit0: file with ACE potential not found or not readable` otherwise). The patch also builds with `gfortran` on CPU.

## Run {: #run }

Run SCF (`input_dft = 'HSE'`) and NSCF on the **same $\bk$-grid** so NSCF matches the SCF ACE projector indices:

```fortran
input_dft             = 'HSE'
nqx1 = 2, nqx2 = 2, nqx3 = 2
ecutfock              = 180
exxdiv_treatment      = 'gygi-baldereschi'
x_gamma_extrapolation = .true.

calculation           = 'nscf'
nbnd                  = 3264
diagonalization       = 'david'
diago_full_acc        = .true.
```

Launch one MPI rank and one k-pool per GPU (using `--gpus-per-node=4 --gpu-bind=single:1` below for **Quantum ESPRESSO `pw.x`**; LORRAX itself uses `--gpus-per-node=4` with `lorrax-run` on Perlmutter):

```bash
export OMP_NUM_THREADS=8 OMP_PLACES=threads OMP_PROC_BIND=spread
export EXX_BLOCK_MB=128 EXX_FUSE=1
srun -N1 -n4 -c32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=single:1 pw.x -nk 4 -in nscf.in
```

- **One pool per GPU & Davidson:** Packing two ranks per GPU runs 3× slower (on 2 nodes use `-N2 -n8 --ntasks-per-node=4` with `-nk 8`). Always use `diagonalization = 'david'` (CG applies the ACE projector ~70× more often and runs 2.7× slower than CPU when $>1$ k-point/GPU).
- **Exchange switches:** `EXX_BLOCK_MB=128` + `EXX_FUSE=1` log an `EXX batch:` line on first call (`EXX_BLOCK`/`EXX_NFFT` override counts directly).
- **Symmetry & export:** Keep QE symmetries as on [Required DFT inputs](inputs-from-dft.md) (in magnetic noncollinear HSE06, QE drops time-reversal operations automatically). Export via `pw2bgw.x` + `wfn2hdf.x`; for noncollinear saves, run `pw2bgw.x` from a CPU build of the same source (GPU `pw2bgw.x` is verified only on collinear saves).
- **Band margin:** The NSCF runs two passes (rebuilding ACE on all `nbnd` bands before pass 2). States in the top ~10% of `nbnd` drift high because higher bands are absent from the rebuilt projector (up to 50 meV in bands 396–400 of a 400-band NiO NSCF); compute ~10% extra bands beyond the GW window.

!!! note "QE spin-polarized HSE06 10 meV quirk (unpatched and patched alike)"
    QE skips the screened-exchange gradient term wherever $|\nabla\rho_s| < 10^{-10}$, which happens at inversion-center nuclei on a grid point when symmetry is on (lowering NiO total energy by 0.024 Ry and Ni 3s by 9–10 meV vs `nosym`, with all other bands within 3 meV) and can also vary across NSCF pool layouts in pass 2 (10 meV on Ni 3s, 0.4–1.4 meV on a few empty bands; gap states unaffected). Compare two NSCF runs band-by-band only under identical symmetry and pool layouts.

## Tests {: #tests }

Patched vs. stock QE 7.5 on antiferromagnetic NiO (2×2×2 k and q, same parallel layout; SCF total energies match to $10^{-8}$ Ry, eigenvalues compared to 0.1 meV across both passes):

| NiO 2×2×2 run | Layout | Unpatched | Patched | Max band diff |
|---|---|---:|---:|---:|
| Noncollinear SOC SCF, 48 bands | 1 GPU node (4 A100) | 98 s | 48 s | 0.0 meV |
| Noncollinear SOC NSCF, 100 bands (`EXX_*` on) | 1 GPU node (4 pools) | 18 s | 5 s | 0.2 meV |
| Collinear NSCF, 200 bands (`EXX_*` on) | 1 GPU node (4 pools) | 28.5 s | 7.0 s | 0.0 meV |
| Collinear NSCF, 200 bands (`EXX_*` on) | 2 GPU nodes (8 pools) | — | — | 0.0 meV |
| Collinear NSCF, 200 bands, CPU build | 32 ranks (4 pools) | 219 s | 52 s | 0.0 meV |

Production wall times (patched GPU build without `EXX_*` switches vs. patched CPU build; exchange cost stays steady at 30–34 µs per pair FFT per A100 from 64 to 3264 bands):

| System | Run | Patched GPU (4 A100/node) | Patched CPU |
|---|---|---:|---:|
| Mg₇NiO₈ (2×2×2, $N_v = 136$) | SCF 144 / NSCF 3264 bands | 4m 34s / 7m 16s (1 node) | 24.0m / >3h 12m (2 nodes) |
| NiO (4×4×4, $N_v = 48$) | SCF 64 / NSCF 800 bands | 31m / 22m (1 node) | 36m (4 nodes) / — |

- **Cross-checks:** Symmetry-enabled GPU vs. CPU runs match to printed precision on GaAs (4×4×4, 8 irreducible $\bk$-points) and within 0.3 meV over 400 bands on shifted-mesh NiO; `EXX_BLOCK_MB`/`EXX_FUSE` leave eigenvalues unchanged on NiO (1200 bands) and Mg₇NiO₈ (400 bands).
- **Untested scope:** Γ-only sampling, stress calculations, and ultrasoft/PAW pseudopotentials.

## Using HSE06 WFNs in LORRAX {: #lorrax }

**In progress.** Because LORRAX builds $H^{\mathrm{QP}} = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}$ without reading $V^{xc}$, magnetic HSE06 wavefunctions (NiO, CrCl₃, Mg₇NiO₈) run through `kin-ion`, `dipole`, and `gw` directly, with three caveats:

- **Missing nonlocal-exchange velocity term:** The [velocity operator](../theory/velocity-operator.md) includes $i[V^{\mathrm{NL}}, \hat{\mathbf r}]$ but not $i[V^x, \hat{\mathbf r}]$, underestimating position matrix elements in the $\bq \to 0$ head without raising an error (on 4×4×4 NiO, `[gw]` [`head_correction`](../drivers/gw/keywords.md#head_correction) `= "full"` shifts the gap 0.7 eV above `"off"`). Reference HSE06 GW runs therefore set `[gw] head_correction = "off"`.
- **Nonmagnetic SOC crystals stop at `kin-ion`:** QE noncollinear HSE06 breaks Kramers pairing at $2\times 10^{-6}$ (above LORRAX's $10^{-6}$ time-reversal tolerance; unchanged at `conv_thr = 1d-12`), triggering a time-reversal consistency error on nonmagnetic SOC systems such as GaAs.
- **No LORRAX `nscf` for hybrids:** `psp.run_nscf` supports PBE only and stops on hybrid `.save` directories; generate empty bands with QE.

## Limits {: #limits }

!!! warning "Patch restrictions"
    - **Fixed occupations only:** Smearing or tetrahedra stop with `HYBRID_START occupied-only EXX patch: insulators only`.
    - **Single band group:** Running with `-nb > 1` stops with `HYBRID_START occupied-only EXX patch: run with -nb 1`.

- **CPU pair scan unchanged:** `vexx_k` retains the $O(N_b^3)$ pair scan (negligible at 400 bands, slow above ~2000 bands — use GPUs for large `nbnd`).
- **ACE memory scales with total $N_k$:** QE replicates the ACE projector for all $\bk$-points on every rank (host and GPU), so adding GPUs does not reduce per-rank memory: NiO (4×4×4, 800 bands) takes 17 GB host/rank; Mg₇NiO₈ (8 $\bk$-points, 4900 bands) takes 72 GB/GPU on A100-80GB and OOMs at 6600 bands.
