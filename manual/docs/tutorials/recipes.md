# Metals, HSE06, and QSGW examples

Short, copy-ready Quantum ESPRESSO and `lorrax.in` setups for metals, hybrid-functional starting points, self-consistent QSGW, and vertex-corrected `bse_ladder` screening.
{: .page-summary }

Each example assumes you have skimmed the [MoS₂ + SOC tutorial](mos2-soc.md) and highlights only the flags, environment variables, and pitfalls that change. In every QE input below, use standard unshifted `K_POINTS automatic` with full symmetries on (never `nosym` or `noinv`—unlike BerkeleyGW, LORRAX uses time-reversal symmetry natively and does not need `kgrid.x`). Jump to: [Metal (bcc Fe)](#metal) · [HSE06 starting point (NiO)](#hse06) · [QSGW + rotated-orbital BSE (CrI₃)](#qsgw) · [Vertex-corrected `bse_ladder` (MoS₂)](#ladder).

---

## 1. Metal (ferromagnetic bcc Fe with SOC) {: #metal }

Metals require **Fermi–Dirac smearing** in both Quantum ESPRESSO and LORRAX, and **full-frequency tangential $G_0W_0$** (plasmon-pole models are refused on metals).

=== "QE (`scf.in` / `nscf.in`)"

    ```fortran
    &SYSTEM
      ibrav = 0,  nat = 1,  ntyp = 1
      ecutwfc = 80.0,  ecutrho = 320.0
      noncolin = .true.,  lspinorb = .true.
      starting_magnetization(1) = 0.5
      occupations = 'smearing'
      smearing    = 'fd'          ! Fermi-Dirac required (never MP or MV)
      degauss     = 0.00735       ! ~0.10 eV (~1160 K); match [gw] smearing
      ! In nscf.in: calculation = 'nscf', nbnd = 128 (keep >= 4 spare bands)
    /
    CELL_PARAMETERS bohr
      2.6805466  2.6805466  2.6805466
     -2.6805466  2.6805466  2.6805466
     -2.6805466 -2.6805466  2.6805466
    ATOMIC_SPECIES
      Fe  55.845  Fe_ONCV_PBE_FR.upf
    ATOMIC_POSITIONS crystal
      Fe  0.0  0.0  0.0
    K_POINTS automatic
      12 12 12 0 0 0              ! starter; converge to 16^3 - 20^3
    ```

=== "LORRAX (`lorrax.in`)"

    ```toml
    [system]
    wfn_file           = "WFN.h5"
    pseudo_dir         = "."            # exact UPFs (copies or symlinks fine)
    coulomb_truncation = "none"         # 3D bulk metal (2D metallic slabs unsupported in 1.0)
    kgrid              = [12, 12, 12]   # match NSCF (20x20x20 = 8,000 k fits in 5.9 GB/GPU on 4 nodes)

    [qe2wfn]                            # optional: faster, simpler alternative to pw2bgw.x + wfn2hdf.x
    save_dir = "Fe.save"                # omit if using WFN.h5 from pw2bgw.x + wfn2hdf.x

    [gw]
    calculation          = "g0w0"
    frequency_dependence = "tangential" # required on metals (gn_ppm is refused)
    restart              = "do_preprocessing"
    number_bands         = 120
    nval                 = 16
    ncond                = 16
    smearing             = 0.10         # eV (~1160 K); required on metals, match QE degauss
    broadening           = 0.25         # eV

    [interp_points]
    eqp_tolerance = 5.0
    ```

=== "Run (Perlmutter)"

    ```bash
    module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
    module load lorrax

    lorrax qe2wfn                                    # optional (or use pw2bgw.x + wfn2hdf.x) -> WFN.h5
    srun -N 1 -n 4 --gpus-per-node=4 lorrax gw       # 12^3; use -N 4 -n 16 for 20^3
    ```

**Practical advice:**

- **Smearing:** Use `smearing = 'fd'` with `[gw] smearing` around `0.08–0.15` eV (~900–1700 K); LORRAX refuses zero-temperature, $\Gamma$-only, and Methfessel–Paxton metals.
- **Keep SCF `*.save/` nearby on magnetic metals:** LORRAX checks the SCF density to certify broken time-reversal symmetry cleanly.
- **Dense $\bk$-grids are cheap in memory:** $N_q^0$ streaming keeps `20×20×20` bcc Fe at 5.9 GB/GPU on 4×A100 nodes (~15.9 min).

---

## 2. Hybrid starting point (HSE06 antiferromagnetic NiO with SOC) {: #hse06 }

Because LORRAX builds $H^{\mathrm{QP}} = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}$ directly from `onebody.h5` without needing `vxc_hybrid.dat`, HSE06 wavefunctions run directly under $G_0W_0$ and QSGW. Since `v1.0.1`, `lorrax qe2wfn` stamps `exx_fraction` and `screening_parameter` onto `WFN.h5`, and `lorrax gw` automatically upgrades the $\bq \to 0$ head velocity to $\mathbf{v}^{\mathrm{hyb}} = \mathbf{v}^{\mathrm{DFT}} + D_{\mathbf{k}}(\alpha \Sigma^x_{\mathrm{hyb}})$ via its ISDF exchange pathway—so `head_correction = "full"` works out of the box.

=== "QE (`scf.in` / `nscf.in`)"

    ```fortran
    &SYSTEM
      ibrav = 0,  nat = 4,  ntyp = 3
      ecutwfc = 90.0,  ecutrho = 360.0
      occupations = 'fixed',  noncolin = .true.,  lspinorb = .true.
      starting_magnetization(1) =  0.40,  angle1(1) = 144.7356,  angle2(1) =  45.0
      starting_magnetization(2) =  0.40,  angle1(2) =  35.2644,  angle2(2) = 225.0
      starting_magnetization(3) =  0.00
      input_dft = 'HSE',  nqx1 = 4,  nqx2 = 4,  nqx3 = 4,  ecutfock = 180.0
      exxdiv_treatment = 'gygi-baldereschi',  x_gamma_extrapolation = .true.
      ! In nscf.in: calculation = 'nscf', nbnd = 880 (~10% spare above number_bands = 796)
    /
    &ELECTRONS
      diagonalization = 'david',  diago_full_acc = .true.,  conv_thr = 1.0d-10
    /
    K_POINTS automatic
      4 4 4 0 0 0                     ! MUST match between SCF and NSCF for ACE projectors
    ```

=== "LORRAX (`lorrax.in`)"

    ```toml
    [system]
    wfn_file           = "WFN.h5"     # qe2wfn stamps exx_fraction = 0.25, mu = 0.106
    pseudo_dir         = "."          # exact Ni.upf and O.upf (copies or symlinks fine)
    coulomb_truncation = "none"
    kgrid              = [4, 4, 4]

    [qe2wfn]                          # optional: faster, simpler alternative to pw2bgw.x + wfn2hdf.x
    save_dir = "NiO.save"             # omit if converting with standard pw2bgw.x + wfn2hdf.x

    [gw]
    calculation          = "g0w0"     # or "qsgw"
    frequency_dependence = "tangential"
    restart              = "do_preprocessing"
    head_correction      = "full"     # auto v_hyb = v_DFT + D_k(alpha * Sigma^x_hyb)
    number_bands         = 796
    nval                 = 32
    ncond                = 32
    broadening           = 0.25

    [interp_points]
    eqp_tolerance = 5.0
    ```

=== "Run (Perlmutter)"

    ```bash
    module use /global/cfs/cdirs/m4598/jackm/software/modulefiles

    # 1. GPU HSE06 SCF + NSCF with the shared QE 7.6 build (1 MPI rank & 1 k-pool per GPU)
    module load louiegroup_qe7.6_env
    export EXX_BLOCK_MB=128 EXX_FUSE=1
    srun -N 1 -n 4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
      pw.x -nk 4 -in scf.in
    srun -N 1 -n 4 -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none \
      pw.x -nk 4 -in nscf.in

    # 2. Convert (optional lorrax qe2wfn, or standard pw2bgw.x + wfn2hdf.x) and run LORRAX GW
    module load lorrax
    lorrax qe2wfn                     # optional: reads [qe2wfn] or sole *.save/
    srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
    ```

**Practical advice:**

- **QE GPU settings matter:** Always use `diagonalization = 'david'`, `EXX_BLOCK_MB=128 EXX_FUSE=1`, and `--gpu-bind=none` with `-nk` equal to your GPU count.
- **Match $\bk$-grids and pad empty bands:** Keep identical `K_POINTS` between HSE06 SCF and NSCF so ACE projectors align, and request ~10% extra NSCF bands above `number_bands` so QE's pass-2 ACE shoulder stays above your GW window.
- **Automatic head commutator:** On 796-band AFM-II NiO, upgrading $\mathbf{v}^{\mathrm{DFT}} \to \mathbf{v}^{\mathrm{hyb}}$ takes ~2.5 s, lifts $\varepsilon_0$ from $3.77$ to $4.73$, and shifts the $G_0W_0$ gap by $-0.106\;\text{eV}$. See the [Perlmutter QE 7.6 GPU guide](../using/qe-76-perlmutter.md) for `louiegroup_qe7.6_env` benchmarks/flags and [HSE06 references](../using/hse06-reference.md) for limits (insulators only, nonmagnetic SOC Kramers noise).

---

## 3. Self-consistent QSGW + rotated-orbital BSE (CrI₃) {: #qsgw }

Switching from $G_0W_0$ to QSGW updates both eigenvalues and orbitals self-consistently, automatically enables parallel-transport velocity updates (`sc_head_update = "parallel_transport"`) from `onebody.h5`, and writes the unitary rotations $U_{mn\bk}$ into `sigma_mnk.h5` (`/qp_rotations`). `lorrax downfold` automatically discovers `sigma_mnk.h5`, rotates into the QSGW eigenbasis, and stages a ready-to-run `downfold/lorrax.in` for `lorrax bse` (matching direct un-downfolded QSGW BSE within $< 0.1\;\text{meV}$).

=== "LORRAX (`lorrax.in`)"

    ```toml
    [system]
    wfn_file           = "WFN.h5"
    pseudo_dir         = "."
    coulomb_truncation = "slab"
    kgrid              = [6, 6, 1]

    [gw]
    calculation          = "qsgw"     # switches G0W0 -> self-consistent QSGW
    frequency_dependence = "gn_ppm"   # or "tangential" for full-frequency QSGW
    restart              = "do_preprocessing"
    number_bands         = 600
    nval                 = 24
    ncond                = 24
    broadening           = 0.25

    [gw.sc]
    max_iter = 8                      # max SC iterations (default 10)
    tol_ev   = 0.02                   # stop when max |Delta E_QP| < tol_ev

    [interp_points]
    eqp_tolerance = 5.0

    [downfold]
    output_restart = "downfold"
    mode           = "overlap"        # auto-loads sigma_mnk.h5 /qp_rotations on QSGW
    n_points       = "auto"

    [bse]
    nval               = 8
    ncond              = 8
    number_eigenvalues = 32
    energy_resolution  = 0.05
    haydock            = false        # Davidson (Haydock is G0W0-only)
    omega_range_ev     = [0.0, 5.0, 0.005]
    ```

=== "Run (Perlmutter)"

    ```bash
    module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
    module load lorrax

    RUN="srun -N 4 -n 16 --gpus-per-node=4 lorrax"   # 1 node for smaller cells
    $RUN gw                                          # preproc + QSGW -> eqp1.dat, sigma_mnk.h5
    $RUN downfold                                    # rotated-orbital downfold -> downfold/
    (cd downfold && $RUN bse)                        # QSGW BSE with rotated dipoles
    ```

**Practical advice:**

- **Writing rotated wavefunctions or QSGW dipoles:** If you want rotated QSGW wavefunctions (`WFN_qp.h5`) or QSGW dipoles (`dipole_qsgw.h5`) on disk for external analysis, set `write_qsgw_datasets = true` (`lorrax downfold`, `bands`, and `bse` read `sigma_mnk.h5` directly without it).
- **Example runtime:** On 600-band magnetic CrI₃ (`6×6×1`), `do_preprocessing` + 8-iteration `gn_ppm` QSGW + rotated `downfold` + 32-state BSE finishes in ~8 min on 4×A100 nodes (0.19 GB/GPU in BSE).
- **Magnetic broken-TRS crystals:** Keep the SCF `*.save/` directory next to `WFN.h5` so LORRAX certifies the magnetic symmetry group and antiunitary operations cleanly.

---

## 4. Vertex-corrected `bse_ladder` screening ($G_0\hat{W}_0$ / $\mathrm{QSG}\hat{W}$) {: #ladder }

To include electron–hole ladder vertex corrections in the screened interaction $\hat{W}$ (replacing RPA $W$ inside $G_0W_0$ or QSGW), change **one keyword** under `[gw]` on any time-reversal-symmetric insulator:

```toml
[gw]
calculation          = "g0w0"        # or "qsgw" for QSGW-hat
frequency_dependence = "gn_ppm"      # start with gn_ppm; use "tangential" for full frequency
screening            = "bse_ladder"  # replaces default "rpa"
restart              = "do_preprocessing"
```

**Practical advice:**

- **Scaling ($O(N^4)$ vs. $O(N^3)$):** Unlike RPA screening ($O(N^3)$), ladder-corrected screening scales as **$O(N^4)$** with system size because it solves a BSE resolvent at every irreducible $\bq$ and frequency—so cost grows rapidly on larger supercells. Start with `frequency_dependence = "gn_ppm"` and compact $\bk$-grids (e.g., `4×4×4` in 3D or `3×3×1` in 2D) before moving to full-frequency `tangential`, and scale up to 4 nodes (`-N 4 -n 16`) for production cells.
- **TRS certification and coarse-grid gaps:** Keep the QE SCF `*.save/` directory beside `WFN.h5` so LORRAX certifies global time-reversal symmetry (`bse_ladder` refuses broken-TRS magnets in 1.0); `restart = "do_preprocessing"` automatically builds `onebody.h5:/parallel_transport` for `QSGW-hat`. On very coarse 2D grids where the DFT gap is smaller than the exciton binding energy, $G_0\hat{W}_0$ refuses cleanly at the negative-exciton passivity gate (`tangential_gram_valid`); use `QSGW-hat` or a denser $\bk$-grid. See [Ladder vertex corrections](../theory/ladder-w.md) for formalism details.
