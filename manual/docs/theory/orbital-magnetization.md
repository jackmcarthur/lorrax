# Orbital magnetization

`psp.orbital_response.orbital_magnetization` Modern-theory orbital magnetic moment per band and per unit cell from the velocity matrix of a two-component spinor wavefunction.
{: .page-summary }

!!! warning "Under development"
    Orbital magnetization is under active development. Its interface and outputs may change between releases, so validate results independently before publication.

## The modern theory in sum-over-states form {: #om-theory }

The orbital magnetic moment of a crystal cannot be evaluated as the expectation value of $\hat{\mathbf r}\times\hat{\mathbf p}$, because the position operator is ill-defined between periodic Bloch states. Instead, the modern theory of orbital magnetization writes it in terms of $\bk$-derivatives of the cell-periodic states $u_{n\bk}$ [1–5]. For electrons of charge $-e$, with $H_\bk = e^{-i\bk\cdot\br} H e^{i\bk\cdot\br}$, chemical potential $\mu$, and occupations $f_{n\bk}$,

$$
\mathbf M = \frac{e}{2\hbar}\,\mathrm{Im}\sum_n\int\!\frac{d^dk}{(2\pi)^d}\,f_{n\bk}\,\langle\nabla_\bk u_{n\bk}|\times\big(H_\bk+E_{n\bk}-2\mu\big)|\nabla_\bk u_{n\bk}\rangle.
$$

Splitting $H_\bk + E_{n\bk} - 2\mu = (H_\bk - E_{n\bk}) + 2(E_{n\bk} - \mu)$ separates the self-rotation of a wavepacket from the motion of its center of mass, which is weighted by the Berry curvature:

$$
\mathbf m_{n\bk} = \frac{e}{2\hbar}\,\mathrm{Im}\,\langle\nabla_\bk u_{n\bk}|\times\big(H_\bk-E_{n\bk}\big)|\nabla_\bk u_{n\bk}\rangle, \qquad
\boldsymbol\Omega_{n\bk} = -\mathrm{Im}\,\langle\nabla_\bk u_{n\bk}|\times|\nabla_\bk u_{n\bk}\rangle.
$$

At zero temperature, $\mathbf M = \sum_n\int\!\frac{d^dk}{(2\pi)^d}\,f_{n\bk}\big[\mathbf m_{n\bk} + \frac{e}{\hbar}\boldsymbol\Omega_{n\bk}(\mu - E_{n\bk})\big]$. Band-structure plots color each band by its intrinsic moment $\mathbf m_{n\bk}$, whereas only the full integral yields the thermodynamic orbital magnetization. Without spin–orbit coupling, a collinear magnet splits into two spinless channels in which $\mathbf m_{n\bk}$ and $\boldsymbol\Omega_{n\bk}$ are odd in $\bk$, making $\mathbf M$ vanish identically; LORRAX therefore requires a two-component spinor wavefunction.

For $m \neq n$, first-order perturbation theory gives the interband Berry connection $\mathbf A_{mn} = i\langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle = i\mathbf v_{mn}/(E_{n\bk}-E_{m\bk})$ directly from the velocity matrix $\mathbf v_{mn} = \langle m\bk|\partial H_\bk/\partial\bk|n\bk\rangle$ ([Velocity operator](velocity-operator.md)), avoiding any finite differences on the $\bk$-grid. Inserting a complete set of states in Rydberg atomic units ($\mathbf v$ in Ry·bohr, energies in Ry, $\boldsymbol\Omega_{n\bk}$ in bohr$^2$) yields

$$
\frac{\mathbf m_{n\bk}}{\mu_B} = -\frac12\,\mathrm{Im}\sum_{m\neq n}\frac{\mathbf v_{nm}\times\mathbf v_{mn}}{E_{n\bk}-E_{m\bk}}, \qquad
\boldsymbol\Omega_{n\bk} = -\mathrm{Im}\sum_{m\neq n}\frac{\mathbf v_{nm}\times\mathbf v_{mn}}{(E_{n\bk}-E_{m\bk})^2}.
$$

The factor of $\tfrac12$ reproduces the atomic limit $\mathbf m = -\mu_B\mathbf L/\hbar$. Because no spin operator appears in this formula, the relative orientation between orbital and spin moments emerges directly from the calculation.

On a uniform $\bk$-grid with normalized weights $\sum_\bk w_\bk = 1$, the cell volume cancels out of the moment per unit cell $\mathbf m^{\mathrm{orb}} = \Omega_{\mathrm{cell}}\mathbf M$. At Fermi–Dirac temperature $T$, LORRAX evaluates

$$
\frac{\mathbf m^{\mathrm{orb}}}{\mu_B} = \sum_\bk w_\bk\sum_n\Big[f_{n\bk}\,\frac{\mathbf m_{n\bk}}{\mu_B}+\boldsymbol\Omega_{n\bk}\,g(E_{n\bk})\Big], \qquad
g(E) = k_BT\ln\!\big(1+e^{(\mu-E)/k_BT}\big),
$$

where $\mu$ is the fixed-electron-count chemical potential. As $T \to 0$, $g(E)$ reduces to $(\mu - E)\,\theta(\mu - E)$ and the two terms combine into the single sum

$$
\frac{\mathbf m^{\mathrm{orb}}}{\mu_B} = \frac12\sum_\bk w_\bk\,\mathrm{Im}\sum_{n\,\in\,\mathrm{occ}}\;\sum_{m\neq n}\frac{(\mathbf v_{nm}\times\mathbf v_{mn})\,(E_{n\bk}+E_{m\bk}-2\mu)}{(E_{n\bk}-E_{m\bk})^2}
$$

with $\mu$ at midgap. In an insulator with nonzero Chern number, $\mathbf m^{\mathrm{orb}}$ varies linearly with $\mu$ across the gap, which you can inspect using `--mu-scan` in the [standalone command](#om-cli).

The inner sum runs over all bands stored in the velocity file; because terms decay as $1/|E_{n\bk}-E_{m\bk}|$, the truncated sum converges systematically as the stored band ceiling rises. Pairs within the degeneracy threshold $|E_{n\bk}-E_{m\bk}| \le \delta = 1.4\text{ meV}$ are excluded; although individual band moments inside a degenerate multiplet are gauge-dependent, the two excluded terms of each near-degenerate pair cancel pairwise as the splitting vanishes, keeping the per-cell total of a complete multiplet gauge-invariant. Along a band path, the plotted color $\hat{\mathbf n}\cdot\mathbf m_{n\bk}$ is averaged over each degenerate multiplet.

## Interpolating operators in the H-transform basis {: #om-basis }

The Pauli matrices $\sigma_a$, Löwdin atomic-orbital projectors, and Cartesian velocity components all reach arbitrary $\bk$-points through the same $\bk$-independent orthonormal real-space nodal basis $\{Q_\alpha\}$ used by the H-transform method of Wu *et al.* [6] ([H-transform overview](../utilities/htransform.md#how)). Each coarse-grid operator $\hat O$ is projected onto the fitted window $S$ in this basis,

$$
O_{\bk_{\mathrm{co}}}(\alpha,\beta) = \sum_{n,m\in S}\langle Q_\alpha|n\bk_{\mathrm{co}}\rangle\,\langle n\bk_{\mathrm{co}}|\hat O|m\bk_{\mathrm{co}}\rangle\,\langle m\bk_{\mathrm{co}}|Q_\beta\rangle,
$$

Fourier-interpolated across the supercell in the same way as $f(H)$, and rotated into the interpolated eigenstates at each fine $\bk$-point.

Along a band path, the interpolated velocity and eigenvalues enter the sum-over-states formula to give $\mathbf m_{n\bk_{\mathrm{fi}}}$, while `--moments-grid` interpolates $H$ and $\sigma_a$ onto a uniform mesh. By contrast, per-cell orbital totals bypass basis interpolation altogether: LORRAX sums them directly from the stored coarse-grid velocity on the irreducible $\bk$-wedge using star weights and the axial, time-odd point-group action.

## Running orbital-moment calculations {: #om-run }

To color a band path by orbital moment and compute per-cell totals, first build the velocity matrix with `psp.get_dipole_mtxels`, then run `bandstructure.htransform` with `[bands] color = ["orbital", "spin"]` (or pass `--color` on the command line; see [Band structures](../utilities/htransform-bands.md#character)):

```bash
uv run python -u -m psp.get_dipole_mtxels -i lorrax.toml
uv run python -u -m bandstructure.htransform -i lorrax.toml --color orbital --color spin
```

Under `lorrax.toml`, `--color orbital` automatically discovers `dipole_qsgw.h5` or `dipole.h5` in the deck directory; passing `--velocity` overrides auto-discovery and enables per-cell totals even without orbital coloring. Set `--moments-grid NX NY NZ` to interpolate $H$ and $\sigma_a$ onto a uniform mesh and write `moments.txt`, and use `[gw] smearing` (in eV; `occ_smearing_width_ry` in legacy INI) to set a finite Fermi–Dirac temperature $k_B T$ instead of the default $T = 0$ midgap orbital total and $10^{-4}\text{ Ry}$ spin step. For QSGW runs, pass `-wfn WFN_qp.h5 --velocity dipole_qsgw.h5`, whose velocity $U^\dagger(\mathbf v^{\mathrm{DFT}} + D_\bk\Delta H)U$ includes the self-energy commutator $[\mathbf A_\bk, \Sigma_\bk]$ via the Berry connection ([Velocity operator](velocity-operator.md#forms-qp)). Pairing `--velocity` with `--qp-rotations` or `--eqp-file` raises an error because dividing the DFT velocity by quasiparticle energy differences does not equal $\partial H^{\mathrm{QP}}/\partial\bk$.

The quantization axis $\hat{\mathbf n}$ is read from the Quantum ESPRESSO schema that authenticates `WFN.h5`, defaulting to $z$ if none is present. `htransform.out` reports the spin moment with $g_e = 2.00232$, the orbital moment, and their sum along $\hat{\mathbf n}$ in $\mu_B$ per cell. `bands_orbital.png` clips $\hat{\mathbf n}\cdot\mathbf m_{n\bk}$ at its 95th percentile, referencing energies to the path VBM for insulators or QE's DFT $E_F$ for metals, while `band_operators_path.npz` saves the raw path arrays.

<span id="om-cli"></span>For a spinor DFT insulator at $T = 0$, the standalone command `uv run python -u -m psp.orbital_magnetization --wfn WFN.h5` evaluates the zero-temperature per-cell moment directly on the irreducible $\bk$-wedge without an input deck. If `velocity_only.h5` is present in the wavefunction directory, the command loads and validates it; otherwise it evaluates the velocity directly from `*.upf` pseudopotentials. You can generate `velocity_only.h5` beforehand with `psp.get_dipole_mtxels -i lorrax.toml --parallel-transport-out velocity_only.h5 --parallel-transport-velocity-only`, which is required for DFT+U runs. Standard output prints the band edges, indirect gap, a Hellmann–Feynman slope check comparing $\mathrm{Re}\,v_{nn}$ with $\partial E_{n\bk}/\partial\bk$, the spin moment ($g = 2$), and the Cartesian orbital moment vector along with its parallel or antiparallel projection onto the spin axis.

| Flag | Default | Meaning |
|---|---|---|
| `--wfn`, `--nbnd`, `--nocc` | required, WFN bands, `nelec` | Spinor DFT `WFN.h5` (QP WFNs are rejected), inner-sum band ceiling ($\le$ `velocity_only.h5`), occupied count |
| `--mu`, `--mu-scan`, `--deps-tol` | midgap, off, `1.4e-3` eV | Chemical potential (eV); VBM, midgap, and CBM scan; degeneracy cutoff $\delta$ |
| `--pseudo-dir` | WFN dir, `../qe/{scf,nscf}` | UPF directory searched when `velocity_only.h5` is absent |
| `--convergence`, `--per-band`, `--out` | off, off, none | 50/70/85/100% band-ceiling table; top 12 occupied-band terms; `.npz` output |

## Input checks and errors {: #om-refusals }

!!! warning "When the calculation stops"
    - Non-spinor wavefunction (`nspinor != 2`), `--color orbital` without a velocity file, or `--velocity` paired with `--qp-rotations` or `--eqp-file`.
    - Velocity file mismatching the wavefunction basis, format version, band window, $\bk$-grid, or fingerprint, or a QP velocity missing its self-energy commutator term.
    - Zero-temperature total without an integer electron count below a gap (set `[gw] smearing`), no band wholly above $\mu + 10k_B T$, or a `--moments-grid` top band occupied above $10^{-6}$.
    - Standalone command given a QP `WFN.h5`, `--nbnd` exceeding `velocity_only.h5`, missing UPFs when `velocity_only.h5` is absent, or DFT+U without `velocity_only.h5`.

## References {: #refs }

1. T. Thonhauser, D. Ceresoli, D. Vanderbilt & R. Resta, *Phys. Rev. Lett.* **95**, 137205 (2005).
2. D. Xiao, J. Shi & Q. Niu, *Phys. Rev. Lett.* **95**, 137204 (2005).
3. D. Ceresoli, T. Thonhauser, D. Vanderbilt & R. Resta, *Phys. Rev. B* **74**, 024408 (2006).
4. J. Shi, G. Vignale, D. Xiao & Q. Niu, *Phys. Rev. Lett.* **99**, 197202 (2007).
5. D. Xiao, M.-C. Chang & Q. Niu, *Rev. Mod. Phys.* **82**, 1959 (2010).
6. K. Wu, Y. Li, W. Wu, L. Lin, W. Hu & J. Yang, *npj Computational Materials* **11**, 217 (2025); [arXiv:2211.02846](https://arxiv.org/abs/2211.02846).
