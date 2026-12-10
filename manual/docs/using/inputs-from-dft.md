# Required DFT inputs

`WFN.h5` What Quantum ESPRESSO must produce for LORRAX, and how it differs from BerkeleyGW.
{: .page-summary }

Every LORRAX calculation starts from a Quantum ESPRESSO run with norm-conserving UPF pseudopotentials, exported to BerkeleyGW's complex `WFN.h5` format.
{: .lead }

Key differences from BerkeleyGW:

1. **One `WFN.h5` only** — no `WFNq.h5`, `vxc.dat`, or `kih.dat`.
2. **Use QE's `K_POINTS automatic`** — no `kgrid.x` needed ([k-points](#kgrid)).
3. **Keep all symmetries** — do not set `nosym`, `noinv`, or `no_t_rev`; LORRAX unfolds with QE's exact operations.
4. **Stage `*.upf` and `data-file-schema.xml`** in the run directory (or set `[system] pseudo_dir`).

## Workflow {: #chain }

```text
QE scf ──▶ QE nscf (empty states, GW k-grid) ──▶ pw2bgw.x ──▶ wfn2hdf.x ──▶ WFN.h5
   │              └──▶ <prefix>.save/data-file-schema.xml   (symmetry & SOC record)
   └──▶ <prefix>.save/charge-density.*                      (SCF moment, magnetic runs)

QE scf ──▶ psp.run_nscf ──▶ WFN.h5                           (nonmagnetic PBE insulators)
```

| File | Read by | Section |
|---|---|---|
| `WFN.h5` (`[system] wfn_file`) | Every driver and utility | [Export](#pw2bgw) |
| `*.upf` (`[system] pseudo_dir`) | [`kin-ion`](../utilities/kin-ion.md), [`dipole`](../utilities/dipole.md), [`htransform`](../utilities/htransform.md), [`nscf`](../drivers/nscf/index.md) | [Pseudopotentials](#pseudopotentials) |
| `data-file-schema.xml` (or `<prefix>.save`) | WFN loader (symmetry, SOC, magnetic moment) | [Symmetry record](#schema) |

## 1. SCF {: #scf }

Run a converged `pw.x` SCF with norm-conserving UPFs. Noncollinear SOC (`noncolin = .true.`, `lspinorb = .true.` with fully relativistic ONCV UPFs) and scalar (`nspinor = 1`) calculations are supported; collinear spin-polarized `nspin = 2` is not supported (run magnetic systems noncollinear; [Magnets](#magnets)). For 2D slabs (`[system] coulomb_truncation = "slab"`), set `assume_isolated = '2D'` in QE (`psp.run_dense_h` checks this; the QE route does not).

## 2. NSCF {: #nscf }

=== "QE nscf"
    Reuse `scf.in` with `calculation = 'nscf'`, tight `conv_thr = 1.0d-10`, `nbnd` set per [Band counts](#bands), and the unshifted GW mesh under `K_POINTS automatic`:

    ```fortran
    &system
       nbnd = 80
    /
    K_POINTS automatic
     4 4 4 0 0 0
    ```

    Run `pw2bgw.x` right afterward — each `pw.x` call overwrites `<prefix>.save/`.

=== "LORRAX nscf"
    ```bash
    python -u -m psp.run_nscf -i lorrax.toml
    ```

    [`psp.run_nscf`](../drivers/nscf/index.md) rebuilds $H_\bk$ from the QE SCF `.save` using `[nscf]` (`save_dir`, `number_bands`; inherits `[system] kgrid`) and writes `WFN.h5` directly. It validates the `.save` upfront and supports only **nonmagnetic, norm-conserving PBE insulators** (3D or `assume_isolated = '2D'`). Because it writes no XML schema, spinor runs with fully relativistic UPFs require the SCF to share the GW $\bk$-grid so its schema matches ([nscf dependencies](../drivers/nscf/dependencies.md)).

### k-points: QE's automatic grid {: #kgrid }

`kgrid.x` is unnecessary: QE reduces `K_POINTS automatic` with its space group and time-reversal operations, and LORRAX unfolds `WFN.h5` with the same operations ([Symmetry §1.1](../theory/symmetry.md#sym-used)). Setting `wfng_kgrid = .true.` in `pw2bgw.in` records the grid dimensions, which `[system] kgrid` verifies at startup. A `kgrid.x` `K_POINTS crystal` list still works provided every reducing operation is in the WFN header and time reversal was used only where valid; any unreachable full-grid $\bk$-point stops with an error.

## 3. Export: `pw2bgw.x` and `wfn2hdf.x` {: #pw2bgw }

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

- Always set `real_or_complex = 2` (real-flavor `WFN.h5` is unsupported) and keep `wfng_dk1..3 = 0.0` (unshifted GW grid). `vxc_flag` and `kih_flag` stay `.false.` unless comparing with BerkeleyGW.
- Use QE **7.3.1–7.5** so stock `pw2bgw.x` exports magnetic noncollinear symmetry operations correctly (QE 7.2 requires BerkeleyGW 4.0's `pw2bgw_qe7.2_with_spinor_mag.f90` patch, untested with LORRAX).
- **Perlmutter modules:** `berkeleygw/4.0-gcc-12.3` (or `4.0-nvhpc-23.9`) provides `wfn2hdf.x`/`hdf2wfn.x`/`kgrid.x`; `espresso/7.3.1-libxc-6.2.2-cpu` (or `espresso/7.5-libxc-7.0.0-cpu`) provides `pw.x`/`pw2bgw.x`.

## 4. Pseudopotentials {: #pseudopotentials }

`WFN.h5` omits its one-body Hamiltonian, so [`kin-ion`](../utilities/kin-ion.md) computes $\langle m\bk|T+V^{\mathrm{ion}}|n\bk\rangle$ and [`dipole`](../utilities/dipole.md) computes $i[V^{\mathrm{NL}}, \hat{\mathbf r}]$ directly from the exact norm-conserving UPF v2 files (`PP_BETA`, `PP_DIJ`, optional `PP_NLCC`) used in QE.

Search order for `kin-ion` and `dipole`: CLI `--pseudo_dir` (or `--pseudo-dir` on `dipole`) > `[system] pseudo_dir` in `lorrax.toml` > deck directory (`*.upf`, falling back to `*.UPF`) > `../qe/scf` and `../qe/nscf`. `nscf` reads UPFs from `save_dir`. Files match atoms by element header and `WFN.h5` `atyp` (if two files match one element, the last in sorted order wins).

| Condition | `kin-ion`, `dipole` | `nscf` | `psp.run_dense_h` |
|---|---|---|---|
| Missing UPF for any species | Stops with error | Stops with error | Stops with error |
| Ultrasoft or PAW UPF | Accepted (treated as norm-conserving) | Stops with error | Stops with error |
| UPF functional differs from QE (or hybrid/vdW/+U) | Accepted | Stops with error | Stops with error |
| Unparseable file | Skipped with warning | Skipped | Skipped |
| Fully relativistic UPF, spinor WFN, no QE schema | Stops with error | — | — |
| QE `<spinorbit>` true on scalar WFN | Stops with error | — | — |

A `DEGENERACY MISMATCH` in `kin-ion` indicates that $T + V^{\mathrm{ion}}$ splits a degenerate WFN manifold — check that the staged UPFs match the QE run.

## 5. Spinors {: #spinors }

Spinor wavefunctions (`nspinor = 2`, from `noncolin = .true.`) are detected automatically from `WFN.h5`, and spinor bands count singly ([Band counts](#bands)). With fully relativistic UPFs, `data-file-schema.xml` is required ([Symmetry record](#schema)) so `kin-ion` and `dipole` can confirm whether `lspinorb` was active in QE.

## 6. Magnets: broken time reversal {: #magnets }

Run magnetic crystals noncollinear (`noncolin = .true.`, spinor `WFN.h5`); collinear `nspin = 2` stops at load. LORRAX measures time reversal directly on the occupied states ([`LORRAX_TRS_CHECK`](environment.md#lorrax_trs_check)) before any TRS-dependent stage runs. When time reversal is broken:

- **Symmetry & frequency models:** $\bq$ and $-\bq$ are inequivalent and both are computed; $W^c(z)$ includes its odd part (ordered tangential $W$ with high-frequency moments $M_0$–$M_3$, [Tangential W](../theory/tangential-w.md#pen-ordered), or odd-residue GN-PPM).
- **Supported treatments:** Tangential GW (including `head_correction = "full"` on magnetic metals, e.g. ferromagnetic Fe in [Running on clusters](clusters.md#examples)), GN-PPM, COHSEX, and HF all support broken time reversal. Only `[gw] frequency_dependence = "hl_ppm"`, `[gw] screening = "bse_ladder"`, and legacy elementwise `mpa` on metals require time-reversal symmetry ([Symmetry](../theory/symmetry.md#sym-trs-consumers)).
- **Required QE files:** Keep all QE symmetries (never `nosym` or `no_t_rev`), stage the NSCF `data-file-schema.xml` (which marks time-reversal-composed operations), and keep the matching SCF `<prefix>.save` so LORRAX can read the SCF magnetic moment (time reversal holds only below $10^{-4}\,\mu_B$/cell; without it, TRS is conservatively treated as broken and logged under `[2c-TRS]`).

## 7. Band counts {: #bands }

- **Spare band required:** `nbnd` in `WFN.h5` must exceed the top band sum (`number_bands`, or `max(number_bands_chi, number_bands_sigma)`) by at least one band so LORRAX can verify multiplet closure at the upper edge.
- **No split multiplets:** Splitting a degenerate multiplet at the $\zeta$-fit top or an explicit `number_bands_chi`/`number_bands_sigma` stops with an error (using the umbrella `number_bands` logs a `LORRAX SANITY FAILURE` warning on the band-sum check while still stopping on the $\zeta$-fit check).
- **Counting & extrapolation:** Spinor bands count singly (bulk Si SOC has 8 occupied bands vs 4 scalar). Default band extrapolation requires `number_bands_sigma >= 2 * n_occ` ([Band extrapolation](../theory/band-extrapolation.md)).

## 8. Symmetry record {: #schema }

`WFN.h5` stores symmetry matrices but not which operations include time reversal or whether `lspinorb` was set in QE. LORRAX reads both from a `data-file-schema.xml` whose operations and $\bk$-points match `WFN.h5`, searching the run directory and up to two parent directories (directly and under `scf/`, `nscf/`, `qe/scf/`, `qe/nscf/`, and `*.save/`). Nonmagnetic scalar crystals run without it; magnetic crystals and fully relativistic spinor runs require it. Without a matching schema, LORRAX logs `SYMMETRY PROVENANCE WARNING` and treats two-component time reversal as broken (which blocks TRS-only options such as `screening = "bse_ladder"`).

## Common input errors {: #refusals }

!!! warning "Stops with an error"
    - **`WfnLoader: real-flavor WFN unsupported`:** Rerun `pw2bgw.x` with `real_or_complex = 2`.
    - **`WfnLoader: spin-polarized WFN unsupported`:** `nspin = 2` is unsupported; rerun QE noncollinear.
    - **Unreachable $\bk$-point during unfolding:** Stage the matching NSCF `data-file-schema.xml` and SCF `.save`, or regenerate the NSCF with `K_POINTS automatic`.
    - **Missing UPFs or species mismatch:** Stage all `*.upf` files in the run directory or set `[system] pseudo_dir` / `--pseudo_dir`.
    - **Invalid `coulomb_truncation` (`sys_dim`):** Must be `"none"` (`3`), `"slab"` (`2`), or `"box"` (`0`; GW supports `"none"` and `"slab"`).
    - **Missing `<spinorbit>` record or scalar/SOC mismatch:** Stage `data-file-schema.xml`, or match scalar UPFs with scalar WFNs.
    - **Top band reaches `nbnd` or splits a multiplet:** Increase `nbnd` in QE NSCF or move `number_bands*` to a clean multiplet boundary.
