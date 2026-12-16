# Required DFT inputs

`WFN.h5` What Quantum ESPRESSO must produce for LORRAX, and where the workflow diverges from BerkeleyGW.
{: .page-summary }

Every LORRAX run starts from **one Quantum ESPRESSO SCF, one coarse-grid NSCF, and a single zero-flag `lorrax qe2wfn` call**.
{: .lead }

Compared with BerkeleyGW, nearly the entire mean-field scaffolding disappears: no `WFNq`, `WFN_fi`, `WFNq_fi`, `WFN_inteqp`, `vxc.dat`, `kih.dat`, or `kgrid.x`. The $\bq \to 0$ head and optical dipoles are evaluated analytically in `onebody.h5`, while fine grids and band paths come from the in-memory H-transform ([For BerkeleyGW users](berkeleygw-users.md)).

## One coarse workflow {: #chain }

<span id="kgrid"></span><span id="pw2bgw"></span>Run SCF on a converged density mesh, follow with NSCF on the unshifted coarse GW grid (`K_POINTS automatic`), and export before `pw.x` overwrites `<prefix>.save/`:

```bash
pw.x -in scf.in  > scf.out
pw.x -in nscf.in > nscf.out      # unshifted K_POINTS automatic + empty bands
lorrax qe2wfn                    # replaces pw2bgw.x + wfn2hdf.x; zero flags
```

[`lorrax qe2wfn`](../utilities/qe2wfn.md) replaces both `pw2bgw.x` and `wfn2hdf.x` in one parallel streaming pass, with no GPU or JAX dependency. With zero flags it detects a unique `*.save/` (or reads `--save-dir` / `[qe2wfn] save_dir`), writes complex `WFN.h5` from HDF5 or `.dat` saves, and atomically copies `data-file-schema.xml` beside it. Nonmagnetic PBE insulators can also generate empty states via [`lorrax nscf`](../drivers/nscf/index.md). Stock `pw2bgw.x` (`real_or_complex = 2`, `wfng_kgrid = .true.`) plus `wfn2hdf.x` remains supported for BerkeleyGW benchmarks once `data-file-schema.xml` sits beside `WFN.h5`.

## Five mandatory requirements

### 1. Keep full symmetries and the XML schema {: #schema }

Never set `nosym`, `noinv`, or `no_t_rev`. LORRAX unfolds `K_POINTS automatic` using QE's exact space-group and time-reversal operations ([Symmetry](../theory/symmetry.md#sym-used)); `kgrid.x` lists work only when every reducing operation stays in the WFN header. Keep `data-file-schema.xml` beside `WFN.h5`—`lorrax qe2wfn` copies it automatically, and LORRAX also searches `*.save/` up to two parent directories. Because `WFN.h5` omits `t_rev` flags and `<spinorbit>`, a missing schema breaks SOC validation and forces broken-TRS execution.

### 2. Leave multiplet-clean guard bands {: #bands }

Request guard bands in NSCF (`nbnd = number_bands + 4` to `+8`, strictly $\ge \text{number\_bands} + 1$) so neither `number_bands` nor your `[gw]`/`[bse]` `(nval, ncond)` edges slice a degenerate multiplet. Splitting a multiplet breaks little-group closure and halts startup. Band extrapolation also requires `number_bands_sigma >= 2 * n_occ`, with spinor bands counted singly. H-transform runs ([`lorrax bands`](../utilities/htransform.md), fine-grid [`lorrax bse`](../drivers/bse/index.md)) need **all** valence bands from band 1 (barring a $\ge 3\;\text{eV}$ semicore gap) plus at least 4 protecting conduction bands above `[bse] ncond`.

### 3. Match 2D slab and 0D geometry

For 2D slabs, set `assume_isolated = '2D'` ($L_z > 12\;\text{\AA}$, atomic $z$-span $< 40\%$) to match `[system] coulomb_truncation = "slab"`. Bulk 3D cells use `"none"`. Isolated 0D cells (`"box"`) work in preprocessors only; GW and BSE accept `"none"` and `"slab"`.

### 4. Copy—never symlink—the exact UPFs {: #pseudopotentials }

LORRAX evaluates $T + V^{\mathrm{ion}}$ and $i[V^{\mathrm{NL}}, \hat{\mathbf r}]$ directly from QE's norm-conserving UPF v2 files. Stage them in the run directory or `[system] pseudo_dir` so [`lorrax onebody`](../utilities/kin-ion.md) (or `[gw] restart = "do_preprocessing"`) builds `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`). Always `cp`—never `ln -s`—UPFs into QE directories; `pw.x` writes into `<prefix>.save/` and can truncate shared files through symlinks. A `DEGENERACY MISMATCH` signals a UPF mismatch with QE.

### 5. Norm-conserving spinors, magnets, and metals {: #spinors }

<span id="magnets"></span>Use norm-conserving UPFs exclusively (ONCV, SG15, or PseudoDojo; fully relativistic ONCV with `noncolin = .true., lspinorb = .true.` for SOC). Collinear `nspin = 2` halts at load. Run magnets noncollinear (`nspinor = 2`) with full symmetries and keep SCF `<prefix>.save/` accessible for the magnetic moment (TRS holds below $10^{-4}\,\mu_B$/cell; [`LORRAX_TRS_CHECK`](environment.md#lorrax_trs_check)). Tangential GW, GN-PPM, COHSEX, and HF support broken TRS; only `hl_ppm` and `screening = "bse_ladder"` forbid it. Metals require Fermi–Dirac smearing (`smearing = 'fd'`) in QE and `[gw] smearing` (eV) in `lorrax.in`.
