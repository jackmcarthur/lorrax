# Required DFT inputs

`WFN.h5` What Quantum ESPRESSO must produce for LORRAX, and how it differs from BerkeleyGW.
{: .page-summary }

Every LORRAX calculation starts from a Quantum ESPRESSO run with norm-conserving UPF pseudopotentials, exported to BerkeleyGW's complex `WFN.h5` format.
{: .lead }

Four requirements differ most from a standard BerkeleyGW workflow: only a single `WFN.h5` is needed (no `WFNq.h5`, `vxc.dat`, or `kih.dat`), you should use QE's `K_POINTS automatic` rather than `kgrid.x` ([k-points](#kgrid)), you must keep all crystal symmetries (never set `nosym`, `noinv`, or `no_t_rev`), and you must stage `*.upf` (or set `[system] pseudo_dir`) alongside `data-file-schema.xml`, which [`lorrax qe2wfn`](../utilities/qe2wfn.md) copies beside `WFN.h5` automatically.

## Workflow and required files {: #chain }

```text
QE scf ──▶ QE nscf (empty states, GW k-grid) ──▶ lorrax qe2wfn ──▶ WFN.h5 + data-file-schema.xml
   └──▶ <prefix>.save/charge-density.*                             (SCF moment, magnetic runs)

QE scf ──▶ lorrax nscf ──▶ WFN.h5                                  (nonmagnetic PBE insulators)
```

| File | Read by | Section |
|---|---|---|
| `WFN.h5` (`[system] wfn_file`) | Every driver and utility | [Export](#pw2bgw) · [`qe2wfn`](../utilities/qe2wfn.md) |
| `*.upf` (`[system] pseudo_dir`) | [`onebody`](../utilities/kin-ion.md) (`kin-ion`, `dipole`), [`bands`](../utilities/htransform.md), [`nscf`](../drivers/nscf/index.md) | [Pseudopotentials](#pseudopotentials) |
| `data-file-schema.xml` (or `<prefix>.save`) | WFN loader (symmetry, SOC, magnetic moment) | [Symmetry record](#schema) |

## Mean-field SCF and NSCF {: #scf }

Start with a converged `pw.x` SCF calculation using norm-conserving UPF pseudopotentials. Both scalar calculations and noncollinear spin–orbit calculations—using `noncolin = .true.`, `lspinorb = .true.`, and fully relativistic ONCV UPFs—are supported. Collinear spin-polarized `nspin = 2` calculations are not supported, so run magnetic crystals noncollinear instead ([Magnets](#magnets)). For 2D slabs using `[system] coulomb_truncation = "slab"`, set `assume_isolated = '2D'` in Quantum ESPRESSO—`psp.run_dense_h` checks this setting, whereas the QE export route does not.

### NSCF and empty bands {: #nscf }

Because SCF only needs to converge the charge density, it is fastest to run SCF with the occupied orbitals plus a few buffer bands. To generate empty states—typically five to ten times as many conduction bands as occupied bands—or to switch to the GW $\bk$-grid, run a non-self-consistent calculation either in Quantum ESPRESSO or directly in LORRAX.

=== "QE nscf"
    Reuse `scf.in` with `calculation = 'nscf'`, tight `conv_thr = 1.0d-10`, `nbnd` chosen according to [Band counts](#bands), and the unshifted GW mesh under `K_POINTS automatic`:

    ```fortran
    &system
       nbnd = 80
    /
    K_POINTS automatic
     4 4 4 0 0 0
    ```

    Convert `<prefix>.save` with [`lorrax qe2wfn`](../utilities/qe2wfn.md) right after `pw.x` finishes, because each `pw.x` call overwrites `<prefix>.save/`.

=== "LORRAX nscf"
    ```bash
    lorrax nscf                        # auto-discovers ./lorrax.in (or: python -u -m psp.run_nscf -i lorrax.in)
    ```

    [`lorrax nscf`](../drivers/nscf/index.md) (`psp.run_nscf`) rebuilds $H_\bk$ from the QE SCF `.save` using `[nscf]` (`save_dir`, `number_bands`, and the inherited `[system] kgrid`) and writes `WFN.h5` and `nscf.out` directly. It validates the `.save` directory upfront and supports only **nonmagnetic, norm-conserving PBE insulators**, in 3D or with `assume_isolated = '2D'`. Because it writes no XML schema, spinor runs with fully relativistic UPFs require the SCF to share the GW $\bk$-grid so its schema matches ([nscf dependencies](../drivers/nscf/dependencies.md)).

### k-points: QE's automatic grid {: #kgrid }

`kgrid.x` is unnecessary: Quantum ESPRESSO reduces `K_POINTS automatic` with its space group and time-reversal operations, and LORRAX unfolds `WFN.h5` with those exact operations ([Symmetry](../theory/symmetry.md#sym-used)). [`lorrax qe2wfn`](../utilities/qe2wfn.md) reads the Monkhorst–Pack grid straight from `data-file-schema.xml` (or accepts `--kgrid` / `[system] kgrid` if QE ran an explicit list); with `pw2bgw.x`, set `wfng_kgrid = .true.` to record the grid dimensions that `[system] kgrid` verifies at startup. A `K_POINTS crystal` list from `kgrid.x` still works provided every reducing operation is in the WFN header and time reversal was used only where valid; any unreachable full-grid $\bk$-point stops with an error.

## Exporting `WFN.h5` {: #pw2bgw }

=== "lorrax qe2wfn (recommended)"
    [`lorrax qe2wfn`](../utilities/qe2wfn.md) (aliases `lorrax-qe2wfn`, `python -m file_io.qe2wfn`) converts `<prefix>.save/` directly to BerkeleyGW's complex `WFN.h5` in one parallel streaming pass, with zero JAX, GPU, or parallel-HDF5 dependencies. With zero flags it auto-detects a single `*.save/` directory in the current directory, defaults `--out` to `WFN.h5`, auto-selects `min(16, cpus)` parallel workers, reads both modern QE HDF5 (`wfc*.hdf5`) and legacy Fortran binary (`wfc*.dat`) saves, and atomically copies `data-file-schema.xml` beside `WFN.h5`:

    ```bash
    lorrax qe2wfn                      # auto-detects *.save/ -> WFN.h5, auto workers
    # or name the save directory explicitly if multiple *.save/ exist:
    lorrax qe2wfn --save-dir Si.save
    # or drive it from an optional [qe2wfn] table in lorrax.in:
    lorrax qe2wfn -i lorrax.in
    ```

    ```toml
    [qe2wfn]
    save_dir    = "Si.save"
    verify_norm = true   # optional unit-norm check on every state before commit
    ```

    Complex flavor (`real_or_complex = 2`) and `--copy-schema` are both on by default. See the [`qe2wfn` utility reference](../utilities/qe2wfn.md) for band truncation (`--nbnd`), multi-node MPI, and explicit `--kgrid` / `--kshift` overrides.

=== "pw2bgw.x + wfn2hdf.x"
    If you already use BerkeleyGW's toolchain or need `vxc.dat` / `kih.dat` for a BerkeleyGW comparison, export through `pw2bgw.x` and `wfn2hdf.x`:

    ```fortran
    &input_pw2bgw
       prefix = 'Si', real_or_complex = 2, wfng_flag = .true., wfng_file = 'WFN'
       wfng_kgrid = .true., wfng_nk1 = 4, wfng_nk2 = 4, wfng_nk3 = 4
       wfng_dk1 = 0.0, wfng_dk2 = 0.0, wfng_dk3 = 0.0
       vxc_flag = .false., kih_flag = .false.
    /
    ```

    ```bash
    pw2bgw.x -in pw2bgw.in > pw2bgw.out
    wfn2hdf.x BIN WFN WFN.h5
    cp Si.save/data-file-schema.xml .
    ```

    Always set `real_or_complex = 2`, since real-flavor `WFN.h5` files are unsupported, and keep `wfng_dk1..3 = 0.0` for the unshifted GW grid. Leave `vxc_flag` and `kih_flag` at `.false.` unless you are preparing files for a BerkeleyGW comparison.

    Use Quantum ESPRESSO **7.3.1–7.5** so stock `pw2bgw.x` exports magnetic noncollinear symmetry operations correctly; QE 7.2 requires BerkeleyGW 4.0's `pw2bgw_qe7.2_with_spinor_mag.f90` patch, which has not been tested with LORRAX. On Perlmutter, load `berkeleygw/4.0-gcc-12.3` or `4.0-nvhpc-23.9` for `wfn2hdf.x`, `hdf2wfn.x`, and `kgrid.x`, and load `espresso/7.3.1-libxc-6.2.2-cpu` or `espresso/7.5-libxc-7.0.0-cpu` for `pw.x` and `pw2bgw.x`.

## Pseudopotentials and band counts {: #pseudopotentials }

`WFN.h5` holds the wavefunctions and band energies, but not the Hamiltonian that produced them. LORRAX therefore computes the one-body operators directly from the exact norm-conserving UPF v2 files (`PP_BETA`, `PP_DIJ`, and optional `PP_NLCC`) used in Quantum ESPRESSO: [`lorrax onebody`](../utilities/kin-ion.md) (or automatically inside `lorrax gw` when `[gw] restart = "do_preprocessing"`) evaluates `/kin_ion` ($\langle m\bk|T+V^{\mathrm{ion}}|n\bk\rangle$), `/dipole` (including the nonlocal commutator $i[V^{\mathrm{NL}}, \hat{\mathbf r}]$), and `/parallel_transport` in a single pass into `onebody.h5`. Standalone [`lorrax kin-ion`](../utilities/kin-ion.md) and [`lorrax dipole`](../utilities/dipole.md) wrappers remain available.

When searching for UPF files, `onebody`, `kin-ion`, and `dipole` check `--pseudo-dir` / `--pseudo_dir` first, then `[system] pseudo_dir` in `lorrax.in`, then `*.upf` or `*.UPF` in the input directory, and finally `../qe/scf` and `../qe/nscf`. The `nscf` driver reads UPFs directly from `save_dir`. Files are matched to atoms by their element header and `WFN.h5`'s `atyp`; if two files match the same element, the last one in sorted order wins.

| Condition | `onebody` (`kin-ion`, `dipole`) | `nscf` | `psp.run_dense_h` |
|---|---|---|---|
| Missing UPF for any species | Stops with error | Stops with error | Stops with error |
| Ultrasoft or PAW UPF | Accepted (treated as norm-conserving) | Stops with error | Stops with error |
| UPF functional differs from QE (or hybrid/vdW/+U) | Accepted | Stops with error | Stops with error |
| Unparseable file | Skipped with warning | Skipped | Skipped |
| Fully relativistic UPF, spinor WFN, no QE schema | Stops with error | — | — |
| QE `<spinorbit>` true on scalar WFN | Stops with error | — | — |

A `DEGENERACY MISMATCH` in `onebody` (or `kin-ion`) means that $T + V^{\mathrm{ion}}$ splits a manifold that is degenerate in `WFN.h5`. Check that the staged UPFs are the exact files used in the QE calculation.

### Band counts {: #bands }

`nbnd` in `WFN.h5` must exceed the top band sum (`number_bands`, or `max(number_bands_chi, number_bands_sigma)`) by at least one band, because the band above it is what proves the window does not cut a degenerate multiplet. Splitting a multiplet at the top of the $\zeta$-fit window or at an explicit `number_bands_chi` or `number_bands_sigma` stops with an error. Using the umbrella `number_bands` key logs a `LORRAX SANITY FAILURE` warning on the band-sum check while still stopping on the $\zeta$-fit check.

Spinor bands count singly, so bulk Si with spin–orbit coupling has 8 occupied bands compared with 4 in a scalar run. Default band extrapolation also requires `number_bands_sigma >= 2 * n_occ` ([Band extrapolation](../theory/band-extrapolation.md)).

## Spinors, magnets, and symmetry records {: #spinors }

Spinor wavefunctions with `nspinor = 2`, produced by `noncolin = .true.`, are detected automatically from `WFN.h5`, and spinor bands count singly ([Band counts](#bands)). When using fully relativistic UPFs, `data-file-schema.xml` is required ([Symmetry record](#schema)) so `onebody` (`kin-ion` and `dipole`) can confirm whether `lspinorb` was active in Quantum ESPRESSO.

### Magnets and broken time reversal {: #magnets }

Run magnetic crystals noncollinear (`noncolin = .true.`, producing a spinor `WFN.h5`), since collinear `nspin = 2` files stop at load. LORRAX measures time-reversal symmetry directly on the occupied states ([`LORRAX_TRS_CHECK`](environment.md#lorrax_trs_check)) before any TRS-dependent stage runs. When time reversal is broken, $\bq$ and $-\bq$ are inequivalent and both are computed, while $W^c(z)$ acquires an odd frequency part handled by the ordered tangential model with high-frequency moments $M_0$–$M_3$ ([Tangential W](../theory/tangential-w.md#pen-ordered)) or by odd-residue GN-PPM. Tangential GW, GN-PPM, COHSEX, and HF all support broken time reversal, including `head_correction = "full"` on magnetic metals such as ferromagnetic Fe ([Running on clusters](clusters.md#examples)). Only `[gw] frequency_dependence = "hl_ppm"` and `[gw] screening = "bse_ladder"` require time-reversal symmetry ([Symmetry](../theory/symmetry.md#sym-trs-consumers)).

For magnetic crystals, keep all Quantum ESPRESSO symmetries—never set `nosym` or `no_t_rev`—and stage the NSCF `data-file-schema.xml`, which marks the operations composed with time reversal. Keep the matching SCF `<prefix>.save` directory available as well so LORRAX can read the SCF magnetic moment. Time reversal holds only below $10^{-4}\,\mu_B$ per cell; without the SCF moment, time reversal is conservatively treated as broken and logged under `[2c-TRS]`.

### Symmetry record {: #schema }

`WFN.h5` stores symmetry matrices, but it does not record which operations include time reversal or whether `lspinorb` was set in Quantum ESPRESSO. LORRAX reads both from a `data-file-schema.xml` whose operations and $\bk$-points match `WFN.h5`. It searches the run directory and up to two parent directories, checking each folder directly as well as `scf/`, `nscf/`, `qe/scf/`, `qe/nscf/`, and `*.save/`.

Nonmagnetic scalar crystals run cleanly without a schema, whereas magnetic crystals and fully relativistic spinor runs require one. Without a matching schema, LORRAX logs `SYMMETRY PROVENANCE WARNING` and treats two-component time reversal as broken, which prevents TRS-only options such as `screening = "bse_ladder"` from running.

## Common input errors {: #refusals }

!!! warning "Stops with an error"
    - **`WfnLoader: real-flavor WFN unsupported`:** Re-export with `lorrax qe2wfn` (default `--real-or-complex 2`) or rerun `pw2bgw.x` with `real_or_complex = 2`.
    - **`WfnLoader: spin-polarized WFN unsupported`:** `nspin = 2` is unsupported; rerun Quantum ESPRESSO noncollinear.
    - **Unreachable $\bk$-point during unfolding:** Stage the matching NSCF `data-file-schema.xml` and SCF `.save`, or regenerate the NSCF with `K_POINTS automatic`.
    - **Missing UPFs or species mismatch:** Stage all `*.upf` files in the run directory or set `[system] pseudo_dir` or `--pseudo-dir`.
    - **Invalid `coulomb_truncation`:** Must be `"none"` for 3D bulk, `"slab"` for 2D, or `"box"` for 0D preprocessors; GW supports `"none"` and `"slab"`.
    - **Missing `<spinorbit>` record or scalar/SOC mismatch:** Stage `data-file-schema.xml`, or pair scalar UPFs with scalar wavefunctions.
    - **Top band reaches `nbnd` or splits a multiplet:** Raise `nbnd` in QE NSCF or move `number_bands*` to a clean multiplet boundary.
