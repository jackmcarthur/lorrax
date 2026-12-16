# HSE06 references with Quantum ESPRESSO

A Quantum ESPRESSO 7.5 exact-exchange patch that accelerates thousands-of-bands HSE06 NSCF runs on GPUs without altering band energies, plus how LORRAX handles HSE06 wavefunctions.
{: .page-summary }

## The patch {: #patch }

Download [`qe-7.5-exx-fixes.patch`](../assets/qe-patches/qe-7.5-exx-fixes.patch) and apply it at the root of the QE 7.5 source tree before running `configure`:

```bash
patch -p1 < qe-7.5-exx-fixes.patch
```

The patch modifies `PW/src/exx.f90` and `Modules/mp_exx.f90` without altering total energies or band energies ([Tests](#tests)). It is not part of official Quantum ESPRESSO and has not been reviewed by the QE developers. With $N_k$ $\bk$-points, $N_q$ exchange $\bq$-points, $N_b$ bands, and $N_v$ occupied bands, the four changes are:

| Change | Stock QE 7.5 | Patched QE 7.5 |
|---|---|---|
| Occupied-only exchange (`exxinit`, `init_index_over_band`) | Loops over all $N_b$ partner bands, multiplying empty partners by zero after the FFT: $2 N_k N_q N_b^2$ FFTs | Stops at the highest occupied band: $2 N_k N_q N_b N_v$ FFTs, giving a major speedup when $N_b \gg N_v$ |
| Buffer copy (`exxinit`, noncollinear GPU) | Copies the full exchange buffer GPU → host per band and $\bk+\bq$ | Single copy per call |
| Pair scan (`vexx_k_gpu`) | Host scans all $N_b^2$ pairs per band, $\bq$, and 7-band block ($\propto N_q N_v N_b^3$) | Pre-tabulates first and last partners once per call |
| Exchange blocks (`vexx_k_gpu`, optional) | Fixed 7-band blocks, ≤16 pair FFTs, one kernel per band | `EXX_BLOCK_MB` and `EXX_FUSE=1` enlarge blocks and fuse additions (18–25% faster; stock blocks if unset) |

The first change dominates in NSCF runs where $N_b \gg N_v$, the second affects only noncollinear GPU runs, and the third and fourth apply to the shared GPU exchange routine.

## Build {: #build }

Build the patched Quantum ESPRESSO executables on Perlmutter A100 nodes using the NVIDIA toolchain:

```bash
module load gpu PrgEnv-nvidia
module load nvidia/25.9 cudatoolkit/13.0 cray-fftw
./configure MPIF90=ftn F90=ftn CC=cc FC=ftn \
  --with-cuda=$CUDA_HOME --with-cuda-runtime=13.0 --with-cuda-cc=80 \
  --enable-openmp --with-scalapack=no \
  BLAS_LIBS=" " LAPACK_LIBS=" " FFT_LIBS="-L${FFTW_DIR} -lfftw3_omp -lfftw3"
```

Because `configure` leaves the FFT backend unselected under `PrgEnv-nvidia`, update `DFLAGS` and `IFLAGS` in `make.inc` before running `make -j48 pw pp`:

```make
DFLAGS = -D__PGI -D__CUDA -D__FFTW3 -D__MPI -D__MPI_MODULE
IFLAGS = -I. -I$(TOPDIR)/include -I$(FFTW_INC)
```

Fetch `external/devxlib` and `external/mbd` at the commits listed in `external/submodule_commit_hash_records`, since GitLab tag archives omit those submodules. Keep the same HDF5 build setting for both SCF and NSCF so NSCF can read the SCF ACE projectors; a mismatch stops with `aceinit0: file with ACE potential not found or not readable`. The patched sources also compile with `gfortran` on CPU.

## Run {: #run }

Run SCF with `input_dft = 'HSE'` and NSCF on the **same $\bk$-grid** so NSCF matches the SCF ACE projector indices:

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

Launch one MPI rank and one $\bk$-pool per GPU. Notice that the `--gpus-per-node=4 --gpu-bind=single:1` flags below are specifically for **Quantum ESPRESSO `pw.x`**; LORRAX itself launches with `--gpus-per-node=4 lorrax gw` on Perlmutter (binding one GPU per rank automatically):

```bash
export OMP_NUM_THREADS=8 OMP_PLACES=threads OMP_PROC_BIND=spread
export EXX_BLOCK_MB=128 EXX_FUSE=1
srun -N1 -n4 -c32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=single:1 pw.x -nk 4 -in nscf.in
```

Keep one rank and one pool per GPU, because packing two ranks onto a single GPU runs three times slower; on two nodes, use `-N2 -n8 --ntasks-per-node=4` with `-nk 8`. Always choose `diagonalization = 'david'`, since conjugate gradient applies the ACE projector roughly 70 times more often and runs 2.7× slower than CPU whenever there is more than one $\bk$-point per GPU. Setting `EXX_BLOCK_MB=128` and `EXX_FUSE=1` enlarges the exchange blocks and fuses GPU additions, printing an `EXX batch:` line on the first call; `EXX_BLOCK` and `EXX_NFFT` set the block and FFT counts directly.

Keep Quantum ESPRESSO symmetries enabled as on [Required DFT inputs](inputs-from-dft.md), noting that QE automatically drops time-reversal operations in magnetic noncollinear HSE06 runs. Export wavefunctions straight from `<prefix>.save` with [`lorrax qe2wfn`](../utilities/qe2wfn.md) (`lorrax qe2wfn`, which auto-detects a single `*.save/` directory, defaults `--out` to `WFN.h5`, and auto-selects `min(16, cpus)` workers; or `lorrax qe2wfn --save-dir <prefix>.save`), which replaces `pw2bgw.x` and `wfn2hdf.x`, streams large multi-thousand-band saves at several GB/s without a separate CPU `pw2bgw.x` build, and copies `data-file-schema.xml` beside `WFN.h5`. If you still export with `pw2bgw.x` and `wfn2hdf.x` for a BerkeleyGW comparison, use a CPU build of `pw2bgw.x` from the same source tree on noncollinear saves because GPU `pw2bgw.x` has been verified only on collinear saves.

The NSCF calculation runs two diagonalization passes: the first applies the SCF's ACE projector, which is exact only on the SCF bands, and then QE rebuilds the projector on all `nbnd` bands and diagonalizes again. Because states above `nbnd` are absent from the rebuilt projector, the top ~10% of bands drift high—on NiO, a 400-band NSCF against a 1200-band run drifts by up to 50 meV in bands 396–400—so compute roughly 10% more bands than the GW window reads.

!!! note "QE spin-polarized HSE06 10 meV quirk"
    In both stock and patched QE, the spin-polarized gradient routine skips the screened-exchange term wherever $|\nabla\rho_s| < 10^{-10}$, which occurs at inversion-center nuclei on a grid point when symmetry is enabled. On NiO, that lowers the total energy by 0.024 Ry and the Ni 3s levels by 9–10 meV relative to `nosym`, while all other bands stay within 3 meV. The same sensitivity can also shift Ni 3s by 10 meV and a few empty bands by 0.4–1.4 meV across different NSCF pool layouts during pass 2, leaving gap states unaffected. Compare two NSCF runs band-by-band only when they share the same symmetry and pool layout.

## Tests {: #tests }

The first table compares patched against stock QE 7.5 on antiferromagnetic NiO (2 × 2 × 2 $\bk$ and $\bq$, identical parallel layouts), where SCF total energies match to $10^{-8}$ Ry and eigenvalues are compared to 0.1 meV across both passes:

| NiO 2×2×2 run | Layout | Unpatched | Patched | Max band diff |
|---|---|---:|---:|---:|
| Noncollinear SOC SCF, 48 bands | 1 GPU node (4 A100) | 98 s | 48 s | 0.0 meV |
| Noncollinear SOC NSCF, 100 bands (`EXX_*` on) | 1 GPU node (4 pools) | 18 s | 5 s | 0.2 meV |
| Collinear NSCF, 200 bands (`EXX_*` on) | 1 GPU node (4 pools) | 28.5 s | 7.0 s | 0.0 meV |
| Collinear NSCF, 200 bands (`EXX_*` on) | 2 GPU nodes (8 pools) | — | — | 0.0 meV |
| Collinear NSCF, 200 bands, CPU build | 32 ranks (4 pools) | 219 s | 52 s | 0.0 meV |

The next table reports production wall times for the patched GPU build without `EXX_*` switches against the patched CPU build. Across 64 to 3264 bands, the exchange build holds steady at 30–34 µs per pair FFT per A100:

| System | Run | Patched GPU (4 A100/node) | Patched CPU |
|---|---|---:|---:|
| Mg₇NiO₈ (2×2×2, $N_v = 136$) | SCF 144 / NSCF 3264 bands | 4m 34s / 7m 16s (1 node) | 24.0m / >3h 12m (2 nodes) |
| NiO (4×4×4, $N_v = 48$) | SCF 64 / NSCF 800 bands | 31m / 22m (1 node) | 36m (4 nodes) / — |

Additional cross-checks confirm that symmetry-enabled GPU and CPU builds agree to printed precision on 4 × 4 × 4 GaAs (8 irreducible $\bk$-points) and within 0.3 meV over 400 bands on shifted-mesh NiO. Setting `EXX_BLOCK_MB` and `EXX_FUSE` also leaves eigenvalues unchanged on 1200-band NiO and 400-band Mg₇NiO₈. $\Gamma$-only sampling, stress calculations, and ultrasoft or PAW pseudopotentials have not been tested.

## Using HSE06 wavefunctions in LORRAX {: #lorrax }

**In progress.** Because LORRAX builds $H^{\mathrm{QP}} = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}$ without reading $V^{xc}$ (or `vxc_hybrid.dat`), HSE06 saves exported with `lorrax-qe2wfn` run through `kin-ion`, `dipole`, and `gw` directly on magnetic crystals such as NiO, CrCl₃, and Mg₇NiO₈, subject to three current caveats.

First, the [velocity operator](../theory/velocity-operator.md) includes the nonlocal pseudopotential commutator $i[V^{\mathrm{NL}}, \hat{\mathbf r}]$ but not the hybrid exchange commutator $i[V^x, \hat{\mathbf r}]$, which underestimates position matrix elements in the $\bq \to 0$ head without raising an error. On 4 × 4 × 4 NiO, setting `[gw]` [`head_correction`](../drivers/gw/keywords.md#head_correction) `= "full"` shifts the gap 0.7 eV above `"off"`, so reference HSE06 GW runs currently set `[gw] head_correction = "off"`.

Second, nonmagnetic crystals with spin–orbit coupling stop at `kin-ion`. Quantum ESPRESSO's noncollinear HSE06 wavefunctions break Kramers pairing at roughly $2\times 10^{-6}$, above LORRAX's $10^{-6}$ time-reversal tolerance even at `conv_thr = 1d-12`, which triggers a time-reversal consistency error on nonmagnetic SOC systems such as GaAs.

Third, `psp.run_nscf` supports PBE only and stops on hybrid `.save` directories, so empty bands for HSE06 references must come from Quantum ESPRESSO.

## Limits {: #limits }

!!! warning "Patch restrictions"
    - **Fixed occupations only:** Smearing or tetrahedra stop with `HYBRID_START occupied-only EXX patch: insulators only`.
    - **Single band group:** Running with `-nb > 1` stops with `HYBRID_START occupied-only EXX patch: run with -nb 1`.

On CPUs, `vexx_k` retains Quantum ESPRESSO's original $O(N_b^3)$ pair scan, which is negligible at 400 bands but becomes slow above roughly 2000 bands, so use GPUs for large `nbnd`. Finally, QE replicates the ACE projector for all $\bk$-points on every rank in both host and GPU memory, so adding GPUs does not lower per-rank memory: NiO on 4 × 4 × 4 with 800 bands takes 17 GB of host memory per rank, and Mg₇NiO₈ with 8 $\bk$-points takes 72 GB per A100-80GB GPU at 4900 bands before running out of GPU memory at 6600 bands.
