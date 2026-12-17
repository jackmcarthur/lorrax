# HSE06 references with Quantum ESPRESSO

GPU-accelerated HSE06 hybrid starting points in Quantum ESPRESSO for LORRAX $G_0W_0$ and QSGW.
{: .page-summary }

Because LORRAX evaluates $H^{\mathrm{QP}} = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}$ from `onebody.h5` without reading $V^{xc}$ or `vxc_hybrid.dat`, HSE06 wavefunctions run directly under `[gw] calculation = "g0w0"` and `"qsgw"`.
{: .lead }

## Perlmutter module and EXX patch {: #patch }

<span id="build"></span><span id="tests"></span>On Perlmutter, skip compiling Quantum ESPRESSO—the shared module already ships all GPU exact-exchange fixes, large-band `ParO` + `cuSOLVERMp`, and the noncollinear SOC GGA fix (see [Perlmutter QE 7.6 GPU guide](qe-76-perlmutter.md) for full benchmarks and flags):

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load louiegroup_qe7.6_env
```

Self-builders elsewhere can apply [`qe-7.5-exx-fixes.patch`](../assets/qe-patches/qe-7.5-exx-fixes.patch) at the QE 7.5 root (`patch -p1 < qe-7.5-exx-fixes.patch`) before configuring with CUDA and OpenMP; match HDF5 build settings between SCF and NSCF so ACE projectors stay readable.

Modifying only `PW/src/exx.f90` and `Modules/mp_exx.f90` without altering energies, the patch terminates the exchange partner loop at $N_v$ rather than $N_b$, cutting FFTs from $2 N_k N_q N_b^2$ to $2 N_k N_q N_b N_v$ whenever $N_b \gg N_v$. On GPUs, it consolidates noncollinear buffer transfers to one copy per call, pre-tabulates the `vexx_k_gpu` pair scan, and enables fused blocks (`EXX_BLOCK_MB`, `EXX_FUSE=1`). Against stock QE 7.5 on antiferromagnetic NiO, SCF energies match to $10^{-8}\;\text{Ry}$ and NSCF bands agree within $0.0\text{–}0.2\;\text{meV}$, while 3,264-band Mg₇NiO₈ GPU NSCF drops from over 3 h 12 m on two CPU nodes to 7 m 16 s on one A100 node.

## Running HSE06 SCF and NSCF {: #run }

Run SCF (`input_dft = 'HSE'`) and NSCF on the **same $\bk$-grid** so ACE projector indices match. Always use `diagonalization = 'david'` (conjugate gradient applies ACE ~70× more often and cripples GPU throughput) with strictly **one MPI rank and one $\bk$-pool per GPU**:

```fortran
input_dft = 'HSE',  nqx1 = 2, nqx2 = 2, nqx3 = 2,  ecutfock = 180
exxdiv_treatment = 'gygi-baldereschi',  x_gamma_extrapolation = .true.
calculation = 'nscf',  nbnd = 1200,  diagonalization = 'david',  diago_full_acc = .true.
```

```bash
export OMP_NUM_THREADS=8 OMP_PLACES=threads OMP_PROC_BIND=spread
export EXX_BLOCK_MB=128 EXX_FUSE=1
srun -N1 -n4 -c32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=single:1 pw.x -nk 4 -in nscf.in
module load lorrax && lorrax qe2wfn
```

Use `--gpu-bind=single:1` for `pw.x` only; `lorrax gw` binds GPUs automatically. Budget **~10% extra bands** above your GW cutoff, because QE's pass-2 ACE projector omits higher states and pushes the top ~10% upward (up to 50 meV on 400-band NiO). Use standard unshifted `K_POINTS automatic` and keep QE symmetries on (never `nosym`, `noinv`, or `kgrid.x`—LORRAX uses time-reversal symmetry natively, while QE drops TRS automatically on magnetic noncollinear HSE06), then convert `<prefix>.save/` to `WFN.h5` and `data-file-schema.xml` with [`lorrax qe2wfn`](../utilities/qe2wfn.md).

## Using HSE06 wavefunctions in LORRAX {: #lorrax }

Stage `WFN.h5`, `data-file-schema.xml`, and exact UPFs, then launch `lorrax gw` (`calculation = "g0w0"` or `"qsgw"`, `restart = "do_preprocessing"`). `lorrax qe2wfn` stamps `dft_functional`, `exx_fraction`, and `screening_parameter` onto `WFN.h5` (with `data-file-schema.xml` as fallback), and `lorrax gw` automatically upgrades the velocity operator to $\mathbf{v}^{\mathrm{hyb}} = \mathbf{v}^{\mathrm{DFT}} + D_{\mathbf{k}}(\alpha \Sigma^x_{\mathrm{hyb}})$ using its ISDF exchange pathway and `/parallel_transport` Berry links—so `[gw] head_correction = "full"` works out of the box (adding ~2.5 s on 796-band AFM-II SOC NiO, lifting $\varepsilon_0$ from $3.77$ to $4.73$ and shifting the $G_0W_0$ gap by $-0.106\;\text{eV}$). Magnetic insulators (NiO, CrCl₃, Mg₇NiO₈) work directly under two remaining caveats:

1. **Nonmagnetic SOC crystals fail TRS checks.** QE's noncollinear HSE06 breaks Kramers pairing at $\sim 2\times 10^{-6}$ even at `conv_thr = 1d-12`, tripping LORRAX's $10^{-6}$ tolerance on solids like GaAs.
2. **Compute empty states in QE.** `lorrax nscf` is PBE-only and refuses hybrid saves.

## Limits {: #limits }

The occupied-only EXX patch enforces **fixed occupations** (insulators only) and a **single band group** (`-nb 1`). Keep large-`nbnd` runs on GPUs, since CPU `vexx_k` retains QE's $O(N_b^3)$ pair scan. QE replicates ACE projectors for all $\bk$-points on every rank in host and GPU RAM, so adding GPUs never lowers per-rank memory (8-$\bk$ Mg₇NiO₈ uses 72 GB/GPU at 4,900 bands and exhausts A100-80GB at 6,600). Finally, spin-polarized HSE06 skips screened exchange where $|\nabla\rho_s| < 10^{-10}$, shifting deep core levels like Ni 3s up to 10 meV across symmetry or pool changes while leaving gap states untouched.
