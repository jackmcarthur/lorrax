# Real-space (ISDF-free) GW

Opt-in space-time GW without ISDF: $\psi_{n\mathbf{k}}(\mathbf{G})$ stays on its
plane-wave sphere and $\chi_0$ / $\Sigma$ run as pair convolutions through real
space. **`gw.gw_jax` never imports any of these modules**; they remain live as
an unwired reference/diagnostic path (`python -m gw.plane_wave_pipeline`).

## Live modules and stage owners {#owners}

| Stage | Output / role | Live module & owner |
|---|---|---|
| Pair convolution (`'trace'` $\chi_0$, `'scalar'` $\Sigma = -G \odot W$) | Real-space pair sum $X$, optional `ColumnWedge` (`--wedge`), per-stage chunk law | `gw/mixed_basis_pair_convolution.py` (`MixedBasisPairConvolution`) |
| Sphere screening ($v_{\mathbf{q}}(\mathbf{G})$, Dyson, $W_{\mathbf{q}}(\mathbf{G},\mathbf{G}')$) | $W_{\mathbf{q}}$ on the $q$-IBZ sphere via `w_isdf.solve_w` (`v(0) = 0` Γ body only) | `gw/plane_wave_screening.py` (`sphere_coulomb`, `accumulate_chi`, `SphereScreening`) |
| Pipeline driver ($\psi(\mathbf{G}) \to \Sigma_x, \chi(i\omega), W(i\omega)$) | Reuses `WfnLoader.load(k='ibz')`, `ParentGreenCarrier`, `build_G_parents`, `minimax_screening` | `gw/plane_wave_pipeline.py` (`PlaneWaveSystem`, `PlaneWaveGW`, `main`) |

**Normalizations** (pinned against BerkeleyGW band sums):
$\chi_{\mathbf{q}} = -s\,X / (\Omega N_r^2)$ with $s = 2 / (n_{\rm spin} n_{\rm spinor})$,
and $\Sigma_{\mathbf{k}} = -X / (\Omega N_r^2)$.

## CLI invocation and flags {#cli}

Runs one process per GPU (`initialize_communicator_stack(platform="gpu")`):

```bash
python -m gw.plane_wave_pipeline --wfn WFN.h5 --nval NV --nb NB --out pw.json \
    [--wedge] [--screened-coulomb-cutoff RY] [--omega-ry 0.0,0.5]
```

| Flag | Meaning |
|---|---|
| `--wfn` | Input `WFN.h5`; $\psi(\mathbf{G})$, energies, and `SymMaps` are read once. |
| `--nval`, `--nb` | Occupied band count and total bands in $G$, $\chi_0$, and $\Sigma$ (padded to rank count, $\le$ WFN bands). |
| `--wedge` | Use the $r'$-column space-group wedge (`ColumnWedge`); off uses the dense-column schedule. |
| `--screened-coulomb-cutoff` | $\chi/W$ sphere cutoff in Ry (defaults to the $\psi$ sphere cutoff). |
| `--omega-ry` | Comma-separated imaginary frequencies (Ry, default `"0.0,0.5"`) for $\chi(i\omega)$ and $W(i\omega)$. |
| `--out` | Rank-0 JSON report ($\Sigma_x$ at $k$-parents, $\varepsilon^{-1}_{00}(\mathbf{q}; i\omega)$ at $\mathbf{q}\ne 0$, walls, peak GB). |
| `--deck` | **Retired:** raises `NotImplementedError` (the elementwise body-MPA $\Sigma_c$ path was removed; use `gw.gw_jax` with `tangential`/`cd`). |

## Validation and limits {#limits}

Validated on bulk Si ($4^3$, 25 Ry, $24^3$ box, 34 bands, P4 A100): pair
convolution matches dense supercell references to $\le 1.2\times 10^{-15}$
(`n_s = 1/2/4`, including Fe $4^3$ TR-broken `SymMaps`); `--wedge` matches dense
to $3.6\times 10^{-11}$ eV ($\Sigma_x$) and $4\times 10^{-12}$ ($\varepsilon^{-1}$);
ISDF $\Sigma_x$ converges to plane-wave $\Sigma_x$ as 13.7 → 1.36 → 0.54 meV at
480 / 920 / 1440 centroids.

- **Scope limits:** insulators only; bulk 3D only (`sys_dim = 3`); no $\Gamma$
  head ($v(\mathbf{q}+\mathbf{G}=0) = 0$ — comparison ISDF decks must set
  `head_correction = off` and `mc_average_vcoul_body = false`); no band-tail
  extrapolation; no Stage-9 `eqp` write, QSGW loop, tangential $W$, or bispinor wiring.
- **Symmetry & complex-$\tau$ note:** $G$ is built at $k$-parents and $W$ on the
  $q$-IBZ (unfolded on load). Real-$\tau$ antiunitary $W$ reads $\overline{W}$;
  complex-$\tau$ TR-broken $\Sigma_c$ requires the pair-transpose partner path,
  which `'scalar'` currently refuses.

## Live refusal gates {#refusals}

| Gate | Trigger |
|---|---|
| `GATE pw-pipeline-antiunitary` | WFN $k$-wedge contains antiunitary rows (requires a unitary $k$-wedge, e.g. inversion present). |
| `GATE pairconv-scalar-partner` | Transposed partner passed to `'scalar'` pair convolution (needed for TR-broken complex-$\tau$ $W$). |
| `GATE screened-coulomb-cutoff` | `--screened-coulomb-cutoff` at or above the FFT box's measured alias cap. |
| `GATE pairconv-alias`, `GATE pairconv-capacity`, `GATE pairconv-wedge-partner`, `GATE pairconv-wedge-spin` | FFT-box alias margin, single-column batch OOM, antiunitary wedge partner, or unsupported wedge spin. |
| `GATE response-sphere-rows`, `GATE response-sphere-sys-dim` | Mismatched $q$-wedge sphere row counts or unsupported `sys_dim` in `SphereScreening`. |
