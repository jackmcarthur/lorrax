# Hybertsen–Louie generalized plasmon pole

`compute_mode = hl_ppm` replaces each matrix element of the correlation part of
the screened interaction by one symmetric pole pair. Its two parameters are
fixed by the static response and by the first frequency moment, which LORRAX
evaluates directly from the plane-wave $f$-sum rule and valence charge density
$\rho(\mathbf{G})$ (§2).

## 1. Single-pole ansatz

For one matrix element,

$$
\epsilon^{-1}_{GG'}(q,\omega)
=\delta_{GG'}+
\frac{\Omega^2_{GG'}(q)}
{\omega^2-\widetilde\omega^2_{GG'}(q)+i0^+}.
$$

The ansatz decays as $\omega^{-2}$ and satisfies
$\epsilon^{-1}(-\omega)=\epsilon^{-1}(\omega)^*$. For $\omega>0$,

$$
-\operatorname{Im}\epsilon^{-1}(\omega)
=\frac{\pi\Omega^2}{2\widetilde\omega}
\delta(\omega-\widetilde\omega),
$$

so the positive-frequency moments are

$$
M_1=\frac{2}{\pi}\int_0^\infty
\omega\,[-\operatorname{Im}\epsilon^{-1}(\omega)]\,d\omega=\Omega^2,
\qquad
M_{-1}=\frac{2}{\pi}\int_0^\infty
\frac{-\operatorname{Im}\epsilon^{-1}(\omega)}{\omega}\,d\omega
=\frac{\Omega^2}{\widetilde\omega^2}.
$$

Kramers–Kronig ties $M_{-1}$ to the static response,
$\epsilon^{-1}_{GG'}(q,0)=\delta_{GG'}-M_{-1}$, so

$$
\Omega^2=M_1^{\mathrm{sum\ rule}},
\qquad
\widetilde\omega^2_{GG'}(q)
=\frac{\Omega^2_{GG'}(q)}
{\delta_{GG'}-\epsilon^{-1}_{GG'}(q,0)}.
$$

The model reproduces the static inverse dielectric matrix and the $f$-sum
moment exactly and nothing else: it does not fit the loss spectrum. Once
$W(\omega)=\epsilon^{-1}(\omega)v$ has this form, the frequency integral in
$\Sigma$ is analytic. Godby–Needs instead fixes the pole from $W(0)$ and
$W(i\omega_p)$; [MPA](THEORY_mpa_implementation.md) fits several complex poles
to a double-parallel sample set.

## 2. How LORRAX evaluates the G-space HL-GPP model

**Body (`src/gw/hl_ppm.py`).** From static $W_\mathbf{q}(0)$ and the symmetrized
valence density $\rho(\mathbf{G})$, LORRAX reconstructs
$\chi^\mu(\mathbf{q}) = V_\mathbf{q}^+(W_0(\mathbf{q})-V_\mathbf{q})V_\mathbf{q}^+$
and evaluates the plane-wave $f$-sum rule on bounded upper-triangular
$B_G \times B_G$ tiles ($J \ge I$) directly onto 2D square-mesh faces:

$$
\Omega^2_{GG'}(\mathbf{q})
= 2\,v(\mathbf{q}+\mathbf{G})\,(\mathbf{q}+\mathbf{G})\cdot(\mathbf{q}+\mathbf{G}')\,\rho(\mathbf{G}-\mathbf{G}'),
\qquad
\lambda_{GG'}(\mathbf{q}) = \frac{\Omega^2_{GG'}(\mathbf{q})}{\delta_{GG'} - \epsilon^{-1}_{GG'}(\mathbf{q},0)},
$$

using the Zhang *et al.* complex phase rule $\cos\phi = \operatorname{Re}\lambda/|\lambda| > 10^{-4}$
and $\widetilde\omega^2 = |\lambda|/\cos\phi$ (invalid modes follow `ppm_invalid_mode`,
default `static_limit`, matching BerkeleyGW `invalid_gpp_mode 3`). Valid modes are
projected with non-negative 2-node rational weights onto $K = 24$ shared real poles
plus $W^{\mathrm{st}}$ and contracted back into ISDF space. Up to $N_G \le 16{,}384$
(covering 50–80 Ry primitive cells and medium supercells), LORRAX evaluates the exact
full wavefunction sphere with zero cutoff approximation; on very large supercells
($E_{\mathrm{cut}} > 20\;\mathrm{Ry}$ and $N_G > 16{,}384$), LORRAX evaluates the exact
$\mathbf{G}\mathbf{G}'$ sum inside $|\mathbf{q}+\mathbf{G}|^2 \le 20\;\mathrm{Ry}$ and
projects the exact full-cutoff complement
$\Delta W_c^{\mathrm{tail}}(\mathbf{q}, 0) = V_{\mathrm{full}}\chi^\mu V_{\mathrm{full}} - V_{\mathrm{core}}\chi^\mu V_{\mathrm{core}}$
at the free-electron geometric-mean pole $\bar\omega_{\mathrm{tail}} = \sqrt{E_{\mathrm{core}} E_{\mathrm{cut}}}$,
preserving full-wavefunction-cutoff static screening $W_0 - V$ to machine precision.

**Head.** For 3D bulk cells (`sys_dim = 3`), the $q\to0$ head uses the bulk
plasma frequency $\omega_p^2=16\pi N_e/V_{\rm cell}$ (Ry²) and the $f$-sum form
$\widetilde\omega_h^2=\omega_p^2/[1-\epsilon^{-1}_{00}(0)]$
(`gw.head_correction.fit_head_hl_analytic`), as BerkeleyGW does. For 2D slabs
(`sys_dim = 2`), `gw.head_correction.fit_head_hl_slab_2d` integrates the
truncated 2D $f$-sum dispersion
$\widetilde\omega^2(\mathbf{q})=(\omega_p^2/8\pi)[q^2/(-\mathbf{q}^T S\mathbf{q})][1-v_{\rm 2D}(\mathbf{q})\mathbf{q}^T S\mathbf{q}]$
over the exact Wigner–Seitz mini-BZ cubature (matching BerkeleyGW 2D NNS
subsampling without vacuum-height drift) and compresses it onto $K_h=24$
positive real poles.

**Cost.** One static screening solve ($\omega=0$), one IBZ-streamed tiled G-space
projection ($O(N_q^0), O(N_G^0)$ HBM, matching `gn_ppm`), and the shared-pole
$\Sigma^c$ integrator (`SharedPoleSource` in `gw.mpa.sigma`).

## 3. What it refuses

| condition | why |
|---|---|
| `calculation = "qsgw"` / `qp_solver = self_consistent` | `GATE hl_ppm_one_shot_only`: HL-PPM is one-shot $G_0W_0$ only; use `gn_ppm` or `tangential` for QSGW |
| metallic WFN occupations | GN/HL-PPM split bands by a 0/1 step (`gw_config.validate_material_inputs`; [input reference](../input_reference.md)) |
| `screening_diagrams = w_bse` or `w_rpa_resolvent` | a real-axis resolvent $(z-H)^{-1}$ needs a broadening policy the ladder does not have |
| `restart = true` without `zeta_q.h5` | `GATE hl_ppm_requires_zeta`: G-space projection needs live `ZetaG` or saved `zeta_q.h5` |

On a time-reversal-broken deck HL runs the single-residue fit: $W_c$ at a real
frequency outside the spectrum is Hermitian, so one sample cannot separate the
odd residue ([non-Hermitian GN-PPM](gn-ppm-nonhermitian.md)
§6).

## References

- Hybertsen and Louie, *Phys. Rev. B* **34**, 5390 (1986).
- Hybertsen and Louie, *Phys. Rev. B* **37**, 2733 (1988).
- Soininen *et al.*, *J. Phys.: Condens. Matter* **15**, 2573 (2003).
