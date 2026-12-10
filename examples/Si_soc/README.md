# Si with spin–orbit coupling: BerkeleyGW and LORRAX

Fully relativistic bulk Si (`noncolin`, `lspinorb`, two-component spinors) run through both BerkeleyGW and LORRAX from one Quantum ESPRESSO mean field.

| Stage | BerkeleyGW | LORRAX |
|---|---|---|
| ε / W | `epsilon.x` (10 Ry plane waves) | inside `gw.gw_jax` (ISDF, 996 centroids) |
| Σ (G₀W₀) | `sigma.x` (HL-PPM) | `gw.gw_jax` (`frequency_dependence = "hl_ppm"`) |
| QP bands | `inteqp.x` | `bandstructure.htransform` |
| BSE (TDA, 10³) | `kernel.x` + `absorption.x` | `bse.bse_jax` |

DFT and BerkeleyGW inputs match `DFT/silicon_SOC` from [BerkeleyGW-examples](https://github.com/BerkeleyGW/BerkeleyGW-examples) (`73d0f1f`): 25 Ry cutoff, 6×6×6 k-grid (16 IBZ points), 64 bands, 60-band χ₀/Σ sums, QP energies for bands 1–28.

```text
Si_soc/
  pseudo/          Si_FR.UPF (download separately, see below)
  qe/              00-kgrid, 01-scf, 02-wfn ... 06-wfnq_fi
  berkeleygw/      07-epsilon, 08-sigma, 09-inteqp, 10-kernel, 11-absorption
  lorrax/          lorrax.toml (unified GW, BSE, and band-path deck)
```

Download `Si_FR.UPF` (fully relativistic LDA PZ Troullier–Martins) from [BerkeleyGW-examples](https://raw.githubusercontent.com/BerkeleyGW/BerkeleyGW-examples/master/DFT/pseudo/ld1/Si_FR.UPF) into `pseudo/`.

## 1. Quantum ESPRESSO

```bash
cd qe/01-scf
pw.x -in scf.in > scf.out
pw2bgw.x -in pw2bgw.in > pw2bgw.out          # RHO for sigma.x
cd ..
for d in 02-wfn 03-wfnq 04-bands 05-wfn_fi 06-wfnq_fi; do
  mkdir -p $d/silicon.save
  cp 01-scf/silicon.save/data-file-schema.xml 01-scf/silicon.save/charge-density.* $d/silicon.save/
  (cd $d && pw.x -in nscf.in > nscf.out && pw2bgw.x -in pw2bgw.in > pw2bgw.out)
done
```

LORRAX needs only `01-scf` and `02-wfn` (`WFN` on 6×6×6 with 64 bands); `03-wfnq` (`WFNq`), `04-bands` (L–Γ–X–U|K–Γ), and `05-wfn_fi`/`06-wfnq_fi` (shifted 10³) are for BerkeleyGW only. Run `pw2bgw.x` on ≤4 MPI ranks for this cell (more triggers "processes with no planes"); for spinors, stock QE 7.3–7.5 writes `vxc.dat` instead of G-space `VXC`.

## 2. BerkeleyGW

Link inputs into each directory and run `epsilon.cplx.x`, `sigma.cplx.x`, `inteqp.cplx.x`, `kernel.cplx.x`, and `absorption.cplx.x` in order:

| Step | Links |
|---|---|
| `07-epsilon` | `WFN`, `WFNq` |
| `08-sigma` | `WFN_inner` → `02-wfn/WFN`, `RHO`, `vxc.dat`, `eps0mat.h5`, `epsmat.h5` |
| `09-inteqp` | `WFN_co` → `02-wfn/WFN`, `eqp_co.dat` → `08-sigma/eqp1.dat`, `WFN_fi` → `04-bands/WFN_bands` |
| `10-kernel` | `WFN_co`, `eps0mat.h5`, `epsmat.h5` |
| `11-absorption` | `WFN_co`, `WFN_fi`, `WFNq_fi`, `eps0mat.h5`, `epsmat.h5`, `eqp_co.dat`, `bsemat.h5` |

## 3. LORRAX

In `lorrax/`, from `02-wfn` on one Perlmutter GPU node (`--gpus-per-node=4`):

```bash
wfn2hdf.x BIN ../qe/02-wfn/WFN WFN.h5
cp ../qe/02-wfn/silicon.save/data-file-schema.xml .
sed 's/&/\&amp;/g' ../pseudo/Si_FR.UPF > Si_FR.UPF   # ld1.x writes unescaped &INPUT in <PP_INFO>

source $LORRAX/config/perlmutter/gpu_env.sh
RUN="srun -N 1 -n 4 -c 16 --cpu-bind=threads --threads-per-core=1 --gpus-per-node=4 $LORRAX/src/ffi/cpp/select_gpu.sh $LORRAX/.venv/bin/python -u -m"
$RUN centroid.kmeans_cli 1000 -i lorrax.toml         # 1. writes centroids_frac_996.txt (auto-discovered by later steps)
$RUN psp.get_dipole_mtxels -i lorrax.toml            # 2. dipole.h5
$RUN gw.kin_ion_io -i lorrax.toml                    # 3. kin_ion.h5
$RUN gw.gw_jax -i lorrax.toml                        # 4. eqp0.dat, eqp1.dat, qp_wfn_rotations.h5, tmp/
$RUN bse.bse_jax -i lorrax.toml                      # 5. BSE on shifted 10x10x10
$RUN bandstructure.htransform -i lorrax.toml --eqp-file eqp1.dat   # 6. bandstructure.dat
```

`centroid.kmeans_cli` preserves full spatial symmetry orbits, so 1,000 requested points produces 996 (`centroids_frac_996.txt`); omitting `centroids_file` in `[gw]` lets subsequent drivers auto-discover the unique `centroids_frac_*.txt` file. The `sed` escapes `&INPUT` in `<PP_INFO>` so LORRAX's strict XML parser accepts `Si_FR.UPF`.

### `lorrax.toml` key mapping

| `lorrax.toml` key | BerkeleyGW counterpart / note |
|---|---|
| `[system]` `coulomb_truncation = "none"`, `kgrid = [6, 6, 6]` | 3D bulk, 6×6×6 coarse grid check |
| `[gw]` `nval = 8`, `ncond = 20`, `number_bands = 60` | `sigma.inp` bands 1–28; 60-band χ₀/Σ sums (for heavy-element cells with semicore, pick a frontier `nval` subset) |
| `[gw]` `calculation = "g0w0"`, `frequency_dependence = "hl_ppm"`, `band_extrapolation = false` | `sigma.x` `frequency_dependence 1`, truncated band sum |
| `[gw]` `sigma_omega_range = [-15.0, 25.0]`, `broadening = 0.25` | On-shell Σ window rel. midgap (eV); in real-axis GW (`tangential`), `(ω_max − ω_min) / η` controls Σ runtime |
| `[expert]` `ppm_omega_p = 200.0` | HL high-frequency probe above all χ₀ transitions (3.48 Ry max here; 200 Ry reaches the f-sum limit) |
| `[bse]` `kgrid_fine = [10, 10, 10]`, `kshift_fine = [0.47, 0.37, 0.31]` | `absorption.x` shifted `WFN_fi` grid |
| `[bse]` `nval = 8`, `ncond = 8`, `number_cond_bands_coarse = 16`, `eqp_corrections = "eqp1.dat"` | Matching `absorption.inp` band window and QP input |
| `[bands.kpath]` | 202-point L–Γ–X–U\|K–Γ path matching `qe/04-bands` |

`htransform` interpolates bands 1–28 from `[gw] nval`/`ncond` plus 4 guard bands (29–32), applying the mean conduction-band QP shift (`[QP scissor]`) to guard bands above the EQP file; pass `--qp-rotations qp_wfn_rotations.h5` instead of `--eqp-file` to interpolate the full QP Hamiltonian without the Z factor.

## Expected results

Perlmutter (1 node, 4 A100 GPUs), BerkeleyGW 4.0, QE 7.5; 6×6×6 `eqp1` energies in eV:

| Quantity | BerkeleyGW | LORRAX | LORRAX − BGW |
|---|---:|---:|---:|
| DFT gap, indirect / direct at Γ | 0.628 / 2.517 | 0.628 / 2.517 | 0 |
| QP gap, indirect (Γ → X) | 1.270 | 1.231 | −39 meV |
| QP gap, direct at Γ | 3.247 | 3.193 | −54 meV |
| Σx at Γ, VBM / CBM | −12.700 / −5.869 | −12.680 / −5.861 | +20 / +9 meV |
| Σc(E_DFT) at Γ, VBM / CBM | 0.949 / −3.758 | 1.052 / −3.693 | +103 / +65 meV |

Along L–Γ–X–U|K–Γ (aligned to VBM), top valence bands match within +10–14 meV and lowest conduction bands within −44 to −67 meV (bottom valence Γ₆ at −12 eV is +0.18 eV in LORRAX). Remaining Σc differences come from construction: BerkeleyGW's HL first moment uses the density f-sum rule with a 10 Ry ε⁻¹ cutoff, whereas LORRAX fits the 60-band χ₀ at `ppm_omega_p` in the 996-point ISDF basis (25 Ry bare Coulomb).

Lowest TDA excitons (eV, unshifted 10³ benchmark vs upstream shifted `absorption.x`; `lorrax.toml` now sets `kshift_fine = [0.47, 0.37, 0.31]` for an apples-to-apples rerun):

| | BerkeleyGW (shifted) | LORRAX (own eqp1, unshifted) | LORRAX (BGW eqp1, unshifted) |
|---|---:|---:|---:|
| S1 | 3.237 | 3.125 | 3.179 |
| S9 | 3.273 | 3.162 | 3.216 |

(The BerkeleyGW column is the upstream 20-node reference: full diagonalization requires ~310 GB, and PRIMME did not converge on 1 node.)

**Single-node wall times**: BerkeleyGW `epsilon` 25 s, `sigma` 133 s, `inteqp` 5 s, `kernel` 450 s; LORRAX centroids 26 s, dipole 30 s, kin-ion 10 s, GW 81 s, BSE 88 s, `htransform` 30 s.
