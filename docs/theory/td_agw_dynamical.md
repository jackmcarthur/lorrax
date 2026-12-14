# TD-aGW with an instantaneous dynamical self-energy

This page owns the design of a time-dependent GW self-energy that is rebuilt
from the instantaneous state during a TD-aGW propagation: the equations, the
split of the Green function into a frozen and an active part, the static limit
that is the present model, what the scheme conserves and what it loses, which
GW components it reuses, the cost per refresh measured from the GW stage
walls, and the refactors it needs. The static-screening member is implemented
(`tdagw.dynsig`). The GN-PPM member's two GW stages are callable per refresh
from arrays (`gw.ppm_sigma.screening_update`, `window_sigma_c`; §9 items 4–5)
and reproduce a GN-PPM run at t = 0 (§6.1). The collision wiring and earlier
population-based tangential refreshes are described below; the corrected
column-sampled MGKBA split is specified in §1.5. The full-density snapshot
modules implement general lesser/greater bubbles, a reduced rational Keldysh
interaction, and a converged material/coherent-self-energy update. The
`retarded_reference` choice instead builds only the full-density retarded
response and uses an explicitly equilibrium-like pole-branch self-energy
[reference](#retarded-reference). The
explicit `lossless_bath` alternative uses secular screening statistics with
full-density electronic lines, as specified in the
[transition-bath prescription](#lossless-transition-bath). Their
finite rank, support, regulator and refresh approximations are explicit. The
equation of motion, integrators and layout are owned by
[TD-aGW propagation](td_agw_propagation.md); the frozen-W kernel by
[TD-aGW interaction](td_agw.md). Equations in Ry unless stated.

## 1. The scheme {#scheme}

The propagator integrates
$i\dot\rho_k=[H_k(t),\rho_k]+\dots$ with
$H_k=\mathrm{diag}(\varepsilon^{\rm QP}_k)+e\mathbf E\cdot\mathbf r_k+\Delta\Sigma_k(t)$
and reads $\Delta\Sigma$ only through the contract
`apply(params, rho, t) -> dSigma` (`tdagw.self_energy`). The instantaneous
scheme sets

$$
\Delta\Sigma(t)=\Sigma\big[\rho(t)\big]-\Sigma\big[\rho^{\rm eq}\big],\qquad
\Sigma[\rho]=\Sigma^{x}[\rho]+\Sigma^{c}\big[G_{\rho},W_{\rho}\big]+V_H[\rho], \tag{1}
$$

where $G_\rho(\tau)$ is an equilibrium-like Green function built from the
state at time $t$ and $W_\rho$ the RPA screening of that Green function. Every
evaluation is a pure function of $\rho(t)$, so any integrator of the
propagation page may call it; nothing is carried between calls.

### 1.1 The instantaneous state {#state}

The TD window $A=[b_{\rm lo},b_{\rm hi})$ carries $\rho$; every other band of
the GW run's sums is **frozen**: its energy and occupation are the
equilibrium ones. In the window

$$
H^G_{A,k}(t)=\mathrm{diag}\big(\varepsilon^G_{A,k}\big)+\lambda\,\big(K\,\delta\rho^{\rm car}\big)_k
=U_k\,\mathrm{diag}(e_k)\,U_k^\dagger,\qquad
\delta\rho^{\rm car}_k=U_k\,\mathrm{diag}\big(f_k-f^{\rm eq}_k\big)\,U_k^\dagger,\qquad
f_{ik}=\mathrm{Re}\,\big(U_k^\dagger\rho_kU_k\big)_{ii}, \tag{2}
$$

and the instantaneous orbitals are $\tilde\psi_{ik}=\sum_m\psi_{mk}U_{k,mi}$;
$f^{\rm eq}_k$ are the equilibrium occupations of the window bands,
$\rho^{\rm eq}_k=\mathrm{diag}\,f^{\rm eq}_k$.
$\varepsilon^G$ are the energies the GW run's $G$ used (DFT for
`one_shot_dft`), so that $\Sigma[\rho^{\rm eq}]$ is the run's own $\Sigma$
(§6.1). $\lambda=0$ (`dress = "none"`) keeps $U=1$, $e=\varepsilon^G$.
$\lambda=1$ (`dress = "instantaneous"`) dresses the basis with the frozen-W
update $K$ of the **carriers alone**, the population changes $f-f^{\rm eq}$
carried by the instantaneous orbitals, so Eq. (2) is a fixed point in
$(U,e,f)$, solved in every call.

* **Why the carriers alone.** In the instantaneous basis
  $\delta\rho=\delta\rho^{\rm car}+\delta\rho^{\rm sea}+\delta\rho^{\rm coh}$:
  the carriers of Eq. (2), the rotated equilibrium occupations
  $\delta\rho^{\rm sea}=U\mathrm{diag}(f^{\rm eq})U^\dagger-\rho^{\rm eq}$, and
  the coherences $\delta\rho^{\rm coh}=U\,(U^\dagger\rho U)_{i\neq j}\,U^\dagger$.
  Neither the field $e\mathbf E\cdot\mathbf r$ nor $\delta\rho^{\rm coh}$ nor
  $\delta\rho^{\rm sea}$ enters $H^G$. The coherent part of $K\delta\rho$ is the
  induced field (depolarization through $K^H$, the electron–hole attraction
  through $K^W$); it oscillates at $O(E)$ with the drive, like
  $e\mathbf E\cdot\mathbf r$, while $\delta\rho^{\rm car}$ is $O(E^2)$ and moves
  on the envelope. The basis follows the carriers, not the optical cycle, and
  linear response is the BSE (§2). $\delta\rho^{\rm sea}$ is the Fermi sea
  carried along by the rotation it causes: through $K$ it feeds the window's
  static response back into $U$. With the DFT $\varepsilon^G$ of CrI3 516 2v2c
  that response is near-singular: at the fixed point of a weak drive
  $\max|\delta\rho^{\rm car}+\delta\rho^{\rm sea}|$ is 15× the populations.
  Two red twins measure the excluded terms: `dress = "coherent"` dresses with
  the whole $\delta\rho$ (one diagonalization of
  $\mathrm{diag}\,\varepsilon^G+K\delta\rho$) and moves $e$ and $U$ at $O(E)$;
  `dress = "sea_rotation"` dresses with
  $\delta\rho^{\rm car}+\delta\rho^{\rm sea}=U\mathrm{diag}(f)U^\dagger-\rho^{\rm eq}$.
* **The fixed point** (`tdagw.dynsig._population_basis`): from $U=1$,
  $f=\mathrm{diag}\,\rho$, `DRESS_STEPS` = 32 plain evaluations of the map
  $\delta\rho^{\rm car}\mapsto U\,\mathrm{diag}(f-f^{\rm eq})\,U^\dagger$ in a
  static loop, without mixing. Without the sea the rotation feeds back only
  through the carriers it carries, so the contraction factor is of the order
  of the populations times $K$ over the window's splittings. On CrI3
  516 2v2c the plain iteration reaches round-off in 3, 5 and 23 steps at
  populations $5\times10^{-6}$, $5\times10^{-4}$ and $1.2\times10^{-2}$. Its
  contraction factor grows with the populations ($10^{-2}$ per step at
  $5\times10^{-4}$, 0.34 at $1.2\times10^{-2}$, about $p^{1.1}$), so on that
  window 32 steps hold the gate up to populations of about $2\times10^{-2}$
  and the plain map stops contracting near $3\times10^{-2}$ (both
  extrapolated). On the synthetic states of §8 it reaches an absolute residual
  of $10^{-12}$ in 3–7 steps at populations up to $4\times10^{-2}$, 17 on the
  driven state (populations $7\times10^{-2}$) and 36 on the hot-carrier state
  (0.39), which 32 steps leave at $1.1\times10^{-11}$. The sea-rotation map
  contracts only at the static response's rate (Jacobian eigenvalue $-0.88$
  on the synthetic driven state). On CrI3 516 its plain iteration stalls at a
  relative residual of 2.4–$2.7\times10^{-2}$ from step 12 to 40; Anderson
  mixing over 16 steps converges at populations $5\times10^{-6}$
  ($4\times10^{-11}$ relative in 32 steps) and does not at $5\times10^{-4}$.
  A residual $\max|U\mathrm{diag}(f-f^{\rm eq})U^\dagger-\delta\rho^{\rm car}|$
  above `DRESS_TOL` = $10^{-8}$ makes ΔΣ NaN
  (`GATE dynsig_dress_not_converged`, named by `check_state`).

**The approximation for the coherences.** $\rho$ is not diagonal in the
instantaneous basis. The scheme uses it in two ways:

* **Screening** sees only the populations $f$ of Eq. (2): the coherences
  $(U^\dagger\rho U)_{i\neq j}$ are dropped from $\chi_0$. A non-stationary
  state has no frequency-domain $\chi_0$; the dropped part oscillates at the
  transition frequencies and is the $\delta W/\delta G$ term the BSE also
  drops.
* **Exchange** sees the full equal-time $G^<(t,t)=i\rho$: Generalized
  Kadanoff–Baym ansatz (GKBA) in either ordering,
  $G^<(t,t-s)=ie^{-iHs}\rho$ or $i\rho e^{-iHs}$, gives
  $G(0^-)=\rho$ exactly, so the static screened exchange
  $\Sigma^{SX}=-\rho\,W$ keeps every coherence. For a dynamical $W$ the
  earlier correlation construction used the symmetrized GKBA,
  $g_{ij}(\tau)=\tfrac12(e^{-e_i\tau}+e^{-e_j\tau})\,\tilde\rho_{ij}$, a
  coherence entering at both of its energies. The corrected collision uses
  the ordered MGKBA line and column-energy sampling of §1.5 instead.

### 1.2 Frozen and active Green functions {#split}

At a minimax node $\tau$, with $x_n=e_n-e_{\rm sep}$ measured from a mid-gap
separator $e_{\rm sep}$ (lower set L: $x<0$, upper set U: $x>0$), the
spin-resolved Green tiles are

$$
G^{h/p}_{X,k}(\mu s,\nu t;\tau)=\sum_{n\in X}w^{h/p}_{nk}(\tau)\,\psi_{nk,s}(\mu)\psi^*_{nk,t}(\nu),\qquad
w^{h}_n=f_ne^{-|x_n|\tau},\; w^{p}_n=(1-f_n)e^{-|x_n|\tau}, \tag{3}
$$

$G=G_{\rm frozen}+G_{\rm active}(t)$. $G_{\rm frozen}$ (hole tile over the
frozen occupied bands, particle tile over the frozen empty ones) is
**composed at every node from the centroid wavefunctions of every band**,
as the GW $\chi_0$ build does; no $G_R(\tau)$ is stored. $G_{\rm active}$
carries the rotated orbitals $\tilde\psi$ and the populations $f$ and costs
$O(N_kn_An_s^2N_\mu^2)$ per tile.

### 1.3 $\chi_0$ with the split {#chi0}

$\chi_{0,q}(\mu,\nu)=\frac{g_s}{N_k}\sum_k\sum_{a\in k,\,b\in k-q}
\frac{f_a-f_b}{E_a-E_b}\rho_{ab}(\mu)\rho_{ab}^*(\nu)$ (Adler–Wiser over
ordered pairs, $\rho_{ab}=\sum_s\psi_{a,s}\psi^*_{b,s}$, $g_s=1$ for
spinors). Pairs across the gap use the GW run's Laplace rule
$1/x\simeq\sum_l\alpha_le^{-x\tau_l}$; with $f_a-f_b=f_a(1-f_b)-(1-f_a)f_b$
they factorize into two products per node, the second being Pauli blocking
(stimulated emission):

$$
\chi_{0,R}=-2\,\mathrm{Re}\sum_l\alpha_l\Big[G^h_L\star G^{p*}_U-G^p_L\star G^{h*}_U\Big]_{R,\tau_l},\qquad
A\star B^*\equiv\sum_{st}A_R(\mu s,\nu t)B^*_R(\mu s,\nu t), \tag{4}
$$

the spin-traced elementwise product of `gw.w_isdf`'s $\chi_0$ kernel
(`Gc_R` $\cdot$ `conj(Gv_R)`), then $\chi_{0,q}=(g_s/\sqrt{N_k})\,\mathrm{FFT}_R$.
At equilibrium $G^p_L=G^h_U=0$ and Eq. (4) is the run's $\chi_0$. With
$G=G_f+G_a$,

$$
\chi_0=\underbrace{\chi_0^{ff}}_{\rm static}+\chi_0^{fa}(t)+\chi_0^{aa}(t),
$$

and only the terms with an active leg change. Regrouping
$G_{\rm eq}=G_f+G_a(0)$ gives the update without any difference of two
equilibrium-sized products:

$$
\delta\chi_0=\big[\chi_0^{fa}(t)-\chi_0^{fa}(0)\big]+\big[\chi_0^{aa}(t)-\chi_0^{aa}(0)\big]
=-2\,\mathrm{Re}\sum_l\alpha_l\Big[G^h_{\rm eq}\star\delta G^{p*}+\delta G^h\star G^{p*}_{\rm eq}
+\delta G^h\star\delta G^{p*}-G^p_L\star G^{h*}_U\Big]+\chi_0^{ss}, \tag{5}
$$

$\delta G^h=G^h_{a,L}(t)-G^h_{a,L}(0)$, $\delta G^p=G^p_{a,U}(t)-G^p_{a,U}(0)$.
$\chi_0^{ss}$ collects the **same-side pairs** whose populations differ
(carrier intraband pairs, active $\times$ frozen on one side of the gap);
their energy order is not fixed across $k$, so they do not factorize on the
Laplace rule. The prototype sums them exactly at $\omega=0$; production takes
the fractional-occupation contour route of
[metallic MPA screening §1](metallic-mpa-screening.md#11-the-identity-and-the-implemented-form),
whose real-time product $A_q(t)=\sum f_a(1-f_b)e^{-i\Delta t}X_{ab}$ is exact
for any real $f$ (the deck-level Fermi–Dirac gate is a deck rule, not a
kernel limit).

### 1.4 W and the self-energy {#w}

**Current collision admission.** The column-sampled MGKBA entry in
`tdagw.dynsig.window_collision` accepts `collision_screening = frozen`.
The runtime dispatches `joint` and `joint_frozen` to the full-density
`tdagw.snapshot_runtime.snapshot_collision` adapter described in
[the response/noise contract](#keldysh-screening).
Both `refreshed` and `tangential` refuse with
`GATE dynsig_collision_keldysh_screening`: their population-based retarded
refits do not supply the required nonequilibrium lesser interaction.
The refit machinery below is retained for development and its earlier
arithmetic-operator benchmarks; those population-refit modes remain refused.

$\chi_0^{ff}$ is folded once into the run's own $W_0$ at each support $z_s$:

$$
W(z_s,t)=\big[1-W_0(z_s)\,\delta\chi_0(z_s,t)\big]^{-1}W_0(z_s), \tag{6}
$$

the run's Dyson solve with $W_0$ in the place of $v$ (`gw.w_isdf.solve_w`).
Storing $\chi_0^{ff}(\tau)$ per $q$ instead costs
$N_\tau N_qN_\mu^2\cdot16$ B, the class of $W$ at every node: 767 GB at
12×12, $N_\mu=3000$, 37 nodes, against 41 GB for $W_0$ at the two GN
supports (§7). Recomputing $\chi_0^{ff}$ adds only its products, since
$G_{\rm eq}$ is composed anyway for Eq. (5); folding is cheaper in both.

**Static member** (`screening = "static_rpa"`, implemented). One support,
$z=0$; COHSEX with `gw.cohsex_sigma`'s occupied and band-sum completeness
Greens:

$$
\Delta\Sigma=K\delta\rho+\mathcal W[\delta W]\big(-\rho^{\rm eq}_{\rm tot}-\delta\rho+\tfrac12\mathbb 1\big)\Big|_A,\qquad
\mathcal W[W](X)_{k,ij}=\frac1{N_k}\sum_{k'nm}\psi^*_{ik}\psi_{nk'}\,W_{k-k'}\,\psi^*_{mk'}\psi_{jk}\,X_{k',nm}, \tag{7}
$$

$\mathcal W$ being the BSE W-term (`bse_stack_matvec.make_w_term`) on the
full band set; $K\delta\rho$ is the TD model unchanged.

**GN-PPM refreshed-screening machinery** (stages built, §9 items 4–5;
`collision_screening = refreshed` currently refused). Two supports $0$ and
$i\omega_p$, Eq. (6) at
each; the per-element pole fit of `ppm_sigma.fit_ppm` (ordered, since the
magnet and a helicity drive break time reversal: conduction branches take
$R_+=B+D$, valence branches $R_-=B-D$; modes the fit marks invalid enter as
the static $W^c(0)$ term); $\Sigma^c_{ij}(\omega)$ by
the Σ τ sweep with $G=G_{\rm eq}+\delta G$ (symmetrized GKBA for the
coherences, §1.1); the operator at the instantaneous energies, Eq. (8) of §1.5, kept complex
(no Hermitian projection; [on-shell Σ](sigma-on-shell.md) for the
evaluation), rotated back with $U$.

**Tangential refit machinery** (`collision_screening = tangential`, currently
refused by the collision entry). The retained population-based implementation
and earlier arithmetic-operator results use
$W^c(q,z)=\sum_j b_j(q)b_j(q)^\dagger/(z^2-\Omega_j^2)$
with poles shared per $q$ (the even store; the ordered store pairs $q$ with
$-q$). A refresh is a **full refit**: the GW run's own W stage
(`gw.tangential_screening.screen_tangential_poles`: response bank, moments,
constructor) rerun at the instantaneous occupation table — the run's step
occupations outside the window, diag ρ inside (dress none, §1.1) — after the
recipe is re-resolved at that state's census (`bind_tangential_census` +
`resolve_tangential_recipe`). $\chi_0(f(t))$ is the bank's own: it takes
fractional occupations at every complex support natively (the metallic route,
item 3), same-side pairs exact at $z\neq0$; no support is at $z=0$, so no
principal value enters. Eq. (6) is not used: the bank's Dyson solve is the
run's, with $v$. The head is frozen (the refit's `head_correction = off`; the
window Σ adds the run's head). At $\rho^{\rm eq}$ the refit is bitwise the run's
model (§6.1). The static limit subtracted from $\Delta\Sigma^{\rm h}$ is the
equilibrium model's own $W^c(0)$ (`gw.mpa.sigma.tangential_static_wc`; it
differs from the Dyson $W_0$ of the TD model's $K\delta\rho$ by the model's
static error, $1.6\times10^{-5}$ max-relative on 516). Two support sets:
the production ladder re-resolved at every state (V1), or an explicit set
(`collision_spm_support_sites_ev`, "line | imaginary | height" in eV). On 516
the explicit set that works at carrier states is V2′: the ladder plus a low
line at 0.25–2.3 eV, the whole line at height 1.0 eV, and imaginary sites 0.25
and 0.5 eV. An imaginary site at 0.1 eV is refused at carrier states by the
bank's rule construction (the response exponential fit, `tol 1e-8`, fails once
the occupation interval crosses zero); at $\rho^{\rm eq}$ it is admitted. V2′ itself
refits at $\rho^{\rm eq}$ and at the 5% hot state but is refused by
`GATE tangential_gram_valid` at q = 0 at the driven 3×10⁹ V/m states (Gram
min −5.8×10⁻⁷ at 1.5 fs, −7.8×10⁻⁶ at the pulse peak, against the rounding
floor 10⁻⁷; no PSD repair), so a driven run with V2′ stops at its sixth refresh;
V1 refits at every state measured.

**χ₀ in four blocks** (`collision_spm_chi0_active = [a0, a1]`, refits only; unset = the
GW run's one rule on every pair, unchanged). The refit's $\chi_0$ is split by hole space
× electron space, as $\delta\chi_0$ is (§1.3): F, the bands outside the active range
A = [a0, a1), at their 0/1 step; A, with f = diag ρ on the window. Hole weights f
($G^<$), electron weights 1 − f ($G^>$), so
$\chi_0=\chi_0^{FF}+\chi_0^{FA}+\chi_0^{AF}+\chi_0^{AA}$ exactly
(`gw.response_bank.response_blocks`). Each block has its own transition interval,
from band energies only (F's occupied bands as holes, F's empty bands as electrons, every
A band on both sides): on 516 with A = [88, 144), FF 16.19–83.40 eV, FA 6.99–80.15 eV,
AF 0.81–11.64 eV and AA ±8.40 eV (the nearer gaps around the window, 0.01–0.05 eV, would leave
FA and AF barely positive). Only AA crosses zero, and it is built without the
occupation envelope (decay rate 0). The intervals do not depend on f(t), so every
block's rule is built at the first refit and held for the run: no per-refresh rule
construction. Where a sample's AA pencil fails (V2's 0.25 and 0.1 eV sites), the
closed-form imaginary-axis set is taken in Gauss–Legendre panels of at most 384 nodes
with the quadrature's own weights, whose contributions add (`minimax`
`ResponseGroupTree(panels=True)`: 472 nodes at 0.25 eV, 1180 at 0.1 eV). The blocks
share the one compiled direct stream (union band bounds; each block's masked weights
and gauge references as operands) and add into one carry. Dyson, the exact moments
and the constructor are unchanged. A must end at band gaps (FA, AF strictly
positive) and F must stay 0/1, else `GATE response_blocks_*` refuses. On CPU
(`tests/unit/test_unit_response_and_minimax.py`) the four blocks match the exact
ordered-pair scan (`compute_chi0_direct_fractional`) to 8.7×10⁻¹⁰ down to
Im z = 0.1 eV with fractional populations.
Holding the equilibrium poles and refitting only one real residue scale per
pole (V3) leaves 18–28% of the hot state's change of $W^c$ at the fit sites
(V1 target; 48–69% for V2′) and needs negative scales: the poles must move,
so the refresh refits them.

**Head.** The prototype keeps the run's $W_h$ (band-diagonal SX/COH shifts,
[static head](four-current-head-corrections.md#static-head)) frozen: $\delta\chi_0$
carries no $q\to0$ head. The head change is $q\cdot\delta S\cdot q$ from the
window's dipoles and populations (the `qsgw_head` route), plus a Drude term
once carriers exist (§4).

### 1.5 The on-shell collision term {#damping}

The corrected frozen-Hamiltonian Markov GKBA (MGKBA) prescription samples a
retarded self-energy on the **column energy**. It replaces the arithmetic
average of two on-shell tables as the collision definition. At each refresh,
$H_s=U E U^\dagger$, $\rho'=U^\dagger\rho U$ and, for $\tau>0$,

$$
g^<(\tau)=i\Psi'\rho'e^{-iE\tau}\Psi'^\dagger,\qquad
g^>(\tau)=-i\Psi'(1-\rho')e^{-iE\tau}\Psi'^\dagger.
$$

The ordering follows by putting the free evolution of $\rho(t-\tau)$ into
GKBA; it retains the full matrix $\rho'$. With
$\bar\Sigma^\gtrless(z)=\int_0^\infty d\tau\,e^{iz\tau}\Sigma^\gtrless(\tau)$,
define $A_{{\rm in},ab}=-i\bar\Sigma^<_{ab}(E_b+i\eta)$ and
$A_{{\rm out},ab}=i\bar\Sigma^>_{ab}(E_b+i\eta)$. For the frozen equilibrium
$W$ branch executor, its time-ordered hole table must first become retarded:

$$
R_p=\mathrm{cond}[1],\qquad R_h=\mathrm{val}[0]^\dagger,\qquad
M=R_p+R_h+S_{\rm static},\qquad A_{\rm in}=iR_h,
$$

where $S_{\rm static}$ is the separately Hermitian static coherent term, when
present. Slot 1 is the column-energy particle table; adjointing slot 0 of the
hole table reverses its time ordering and supplies its column-energy table.
Do not adjoint slot 1 or average slots before this conversion. The resulting
split, rotated back with $U$, is

$$
\Gamma=i\big[(R_p+R_h)-(R_p+R_h)^\dagger\big],\qquad
D=A_{\rm in}+A_{\rm in}^\dagger,\qquad
C_{\rm raw}=-i[\operatorname{Herm}M,\rho]
-\tfrac12\{\Gamma,\rho\}+D. \tag{8}
$$

Without the separately coherent static term this equals
$A_{\rm in}(1-\rho)+(1-\rho)A_{\rm in}^\dagger
-A_{\rm out}\rho-\rho A_{\rm out}^\dagger$, since
$A_{\rm in}+A_{\rm out}=i(R_p+R_h)$. Moving
$\operatorname{Herm}M$ into the coherent Hamiltonian removes its commutator
from the collision. In the legacy frozen-screening path, the static
screened-exchange response already present in $K\delta\rho$ must also be
removed from the added coherent correction, using the same full density matrix
and equilibrium $W_0$. Joint screening instead uses bare HF increments and
requires no such static subtraction. A time-ordered total or
the Hermitian part of an arithmetic on-shell average is not this $M$.

**Optional counterterm.** `raw` uses $C_{\rm diss}[\rho]=
-\tfrac12\{\Gamma[\rho],\rho\}+D[\rho]$ without subtraction.
`subtracted` adds the counterterm $-C_{\rm diss}[\rho^{\rm eq}]$ to make the
reference state stationary for the chosen frozen coefficients. This is an
additional approximation, not a Keldysh identity or a positivity argument.
With finite $\eta$, sharp occupations need not obey exact detailed balance;
raw equilibrium residuals and their $\eta$ convergence must be measured.
Recomputing the counterterm on a nonequilibrium $W(t)$ can remove physical
excitation by its lesser component, so the existing `rebase` option is not a
derivation of a full nonequilibrium collision operator.

* **Particle number.** Matching active internal and external state spaces,
  reciprocal vertices, bosonic endpoint relations and common quadrature are
  required for the self-consistent trace cancellation. Window leakage and
  nonreciprocal PPM fits must be measured. Even if the freshly evaluated
  $\sum_k\operatorname{Tr}C[\rho_*]$ vanishes, holding $D[\rho_*]$ and
  $\Gamma[\rho_*]$ gives
  $\sum_k\operatorname{Tr}C_{\rm held}[\rho]=
  \sum_k\operatorname{Tr}(D[\rho_*]-\Gamma[\rho_*]\rho)$, which generally
  changes as $\rho$ evolves. Refresh residual and trajectory number drift are
  separate diagnostics; cadence convergence is required.
* **Positivity.** For fixed held coefficients write the absolute-state flow as
  $\dot\rho=-\tfrac12\{\Gamma,\rho\}+D_{\rm eff}$, where
  $D_{\rm eff}=D$ for `raw` and includes the explicit equilibrium counterterm
  for `subtracted`. The full Pauli interval is invariant for every initial
  state iff $D_{\rm eff}\succeq0$ and
  $\Gamma-D_{\rm eff}\succeq0$. At a state-dependent boundary only their
  restrictions to $\ker\rho$ and $\ker(1-\rho)$, respectively, are required.
  Nonsecular column sampling guarantees neither inequality, even for positive
  spectral residues. Refreshes therefore report the minimum eigenvalues of
  both boundary matrices and of $\rho$; no coefficient or density is clipped.
  A future guaranteed closure must construct positive channel Gramians and
  paired destination-blocked gain/loss terms before summing channels. That can
  retain off-diagonal channels and exact instantaneous number cancellation,
  but it is a different closure, not a repair of Eq. (8). Negative dissipative
  substeps in the cfm4 triple jump would still prevent a guarantee for the
  composed numerical flow; a guaranteed mode needs forward dissipative steps.
  This is not only a warning about arbitrary held matrices: an exact rational
  three-state GW/RPA snapshot with Hermitian reciprocal density vertices,
  positive bare interaction, positive lesser/greater spectra and zero trace
  collision can still point outward on the actual current-density boundary.
  For example, in units with an electronic splitting of one, take
  $H=\mathrm{diag}(0,1,0.37)$,
  $\rho=|+\rangle\langle+|\oplus\tfrac12$ and
  $V=0.1\,[\begin{smallmatrix}a&1\\1&-a\end{smallmatrix}]
  \oplus0.2\sqrt{0.3-a^2}$, $a=0.4\gamma^2$.
  At $\gamma=0.05$, $\eta_{\rm coll}=0.01$, the empty/filled eigenvalue
  derivatives are $-6.65\times10^{-10}$ and $+6.65\times10^{-10}$ respectively
  (no rational fit or equilibrium subtraction). Thus a universal nonlinear
  invariance theorem would also be false. The small size of this example's
  excursion does not bound excursions in a material calculation.
* **Linear response.** Off-diagonal rates and the variation of $D$ couple
  coherences and populations; a scalar sum of two quasiparticle widths is
  valid only after further diagonal restrictions. The static-$W$ limit has
  no dynamical width; its coherent contribution must obey the double-counting
  subtraction above.
* **GN-PPM.** With real pole energies the rates are sums of broadened
  $\delta$ functions at $e_n\pm\Omega$; on a 30×30 mesh they depend on the
  regularization width. The tangential member gives smoother rates.
* **Integrator.** $\Gamma$ and the source
  $S=-\tfrac12\{\Gamma,\rho^{\rm eq}\}+D-C_{\rm diss}[\rho^{\rm eq}]$
  are held between refreshes (§7.1), like $\Delta\Sigma^{\rm dyn}$. The
  last term is omitted for `raw`. The dissipative flow
  $\dot x=-\tfrac12\{\Gamma,x\}+S$ is then affine and is
  solved exactly in the eigenbasis of $\Gamma$,
  $x'_{ab}(\tau)=e^{-(\gamma_a+\gamma_b)\tau/2}x'_{ab}(0)+\tau\,\varphi_1\big((\gamma_a+\gamma_b)\tau/2\big)S'_{ab}$
  with $\varphi_1(z)=(1-e^{-z})/z$. It is composed with the commutator flow
  by the triple jump, as the $\Gamma$ remainder is now, and is $k$-local: two
  $n_A\times n_A$ products per $k$ and application.
* **Code seam.** `window_sigma_c` supplies the branch pair tables. The collision
  consumer must construct Eq. (8) from the specified slots; its total
  time-ordered `onshell` table is not the retarded coherent operator.

**Branch executor, split refresh, and instantaneous vertex pairing.**
The wiring path is `window_sigma_c(branches=True)` → `tdagw.collision` (rates,
$C[\rho]$, held flow, Hermitian update) → `tdagw.propagate.collision_program`
(one jitted `shard_map`) → `ops.collision`, refreshed at chunk ends by
`tdagw.dynsig.window_collision` (`[lorrax] collision*` keys in
[input reference](../input_reference.md#td-agw)):

* **Branch capture & hole conversion.** `gw.mpa.sigma._integrate_sigma_batches(keep_branches=True)`
  folds particle and hole accumulators separately in one sweep (splitting the
  $q\to 0$ head by $f/(\delta+z)$ vs $(1-f)/(\delta-z)$ and keeping the
  invalid-pole static term Hermitian). Slot conversion takes
  $R_p=\mathrm{cond}[1]$ and $R_h=\mathrm{val}[0]^\dagger$ (pinned by
  `tests/gates/gate_tdagw_dynsig_sigma.py` G7/R5). Positivity is measured per
  refresh (smallest eigenvalues of $\Gamma$, $D$, and $\rho$ bounds), not assumed.
* **Held Hermitian term & integrators.** Since $K\delta\rho$ already carries
  $-W^c(0)\delta f$, `collision_hermitian = dynamic` (default) subtracts the
  static-$W$ change (`window_sigma_c(static_limit=True)`); `full` retains the
  literal difference and `none` drops it. Explicit integrators (`dp54`, `rk4`,
  `etdrk4`) add $-\tfrac12\{\Gamma,x\}+S$ to the RHS; `magnus2`/`cfm4` compose
  the exact affine flow in the remainder slot (Strang / triple jump). Refreshes
  by cadence (`collision_refresh_fs`) or $\max|\delta f|$ (`collision_refresh_df`)
  pass fixed-shape operands so the chunk program never retraces. GN-PPM poles
  are obtained via `gw.ppm_pipeline.observe_window_sigma_source` (restarts with
  collision active refuse via `GATE td_collision_restart`).
* **Split refresh (`collision_refresh_sweep = active`).** With frozen $W$,
  $\Sigma=\Sigma^F+\Sigma^A[f]$ (`gw.ppm_sigma.InternalBands`;
  `window_sigma_c(internal="frozen"|"active")`): frozen bands $\Sigma^F$ are
  swept once at $t_0$ and each refresh sweeps only the active window $\Sigma^A$
  on a held quadrature session (`window_sigma_plan(window_only=True)`) with all
  active states live in both branches, avoiding one-shot rule-switching jumps
  at `OCCUPATION_WEIGHT_FLOOR` ($10^{-5}$). Earlier population-only
  `collision_screening = refreshed` / `tangential` routes remain refused (§7.1).
* **Instantaneous basis & non-diagonal $G$ builder.** Under
  `collision_basis = instantaneous`, the legacy frozen-screening path forms
  $$
  H^s=\mathrm{diag}(e_{\rm ref})+K_{W_0}[\rho-\rho^{\rm eq}]+V_{\rm dyn}
  =U\,\mathrm{diag}(E)\,U^\dagger,\qquad
  V_{\rm dyn}=\Delta M_H-\Delta M_H^{\rm static}, \tag{8b}
  $$
  (whereas joint screening reconstructs bare HF from authenticated kinetic/ionic,
  Hartree, and Fock matrices). `tdagw.dynsig.collision_snapshot_state` iterates
  the coherent map and eigenpairs with linear/Anderson mixing ($\le 5$ history)
  to `collision_snapshot_tol_ev` (refusing if `collision_snapshot_steps` is
  exhausted); frozen bands stay at $\epsilon^G+\Delta_{\rm edge}$ and rotate on
  their external leg. The Σ executor builds non-diagonal internal lines
  $G_k(\mu,\nu,\tau)=L_k\,\mathrm{diag}(w(\tau))\,R_k^\dagger$ via
  `ParentGreenCarrier.green_left`/`green_right` ($C=\rho'$ hole, $1-\rho'$
  particle, live above $10^{-5}$):
  $$
  G_L=\Psi' e^{-iE\tau}C\,\Psi'^\dagger:\ L=\Psi',\ R=\Psi'C;\qquad
  G_R=\Psi' C\,e^{-iE\tau}\Psi'^\dagger:\ L=\Psi'C,\ R=\Psi'. \tag{8c}
  $$
* **Vertex pairing & particle-number contract.** Each external index pairs with
  the internal line on its own vertex: $T_1=\Sigma_{ij}(E_i)$ takes $G_L$ and
  $T_2=\Sigma_{ij}(E_j)$ takes $G_R$ (`collision_internal_pairing = vertex`,
  two sweeps), feeding $R_p=\mathrm{cond}[1]$ and $R_h=\mathrm{val}[0]^\dagger$
  into Eq. (8) without arithmetic averaging (the $q\to 0$ head pairs $C_{ij}h_i$
  and $C_{ij}h_j$). Because the earlier `symmetric` ($\tfrac12\{g(E),\rho'\}$),
  populations-only internal lines, and all-band rate intermediates violate
  column-sampled particle conservation at $O(10^{-2}\text{–}10^{-1})$ (vs
  $\sim 10^{-8}$ quadrature accuracy for `vertex` + closed active full $\rho$
  in `tests/gates/gate_tdagw_collision_instbasis.py`), collision propagation
  refuses all three and reports both the fresh generator's weighted number
  residual/flux ratio and the held-interval trace drift per refresh.

#### Full-matrix nonequilibrium screening {#keldysh-screening}

`collision_screening = joint` constructs the snapshot interaction.
With `collision_statistics = finite_lag` this uses the full-density bubbles
and general response/noise realization described below; `retarded_reference`
uses their full-density retarded difference with an equilibrium-like
self-energy reference; `lossless_bath`
selects the separate [secular transition-bath prescription](#lossless-transition-bath).
`joint_frozen` uses the identical reduced equilibrium interaction throughout
the run, providing a matched screening control. The passive GW tangential
constructor retains its original contracts, owned by
[tangential theory](tangential-w-model.md) and its
[implementation](../architecture/tangential_model.md). The earlier
population-only `refreshed` and `tangential` TD modes remain refused.

The snapshot stationary closure uses the one-sided transform
$\bar X(z)=\int_0^\infty d\tau\,e^{iz\tau}X(\tau)$ and its inverse/full
Fourier normalization first. Under the anti-adjoint negative-lag extension,
$\widehat X_\eta(\omega)=\bar X(\omega+i\eta)
-\bar X(\omega+i\eta)^\dagger$. The required identities are

$$
P^R=\bar P^>-\bar P^<,\qquad
P^R-P^A=\widehat P^>-\widehat P^<,\qquad
W^R=(1-vP^R)^{-1}v,\qquad
\widehat W^<=W^R\widehat P^<W^A,
$$

$$
\widehat W^>-\widehat W^<=W^R-W^A
=W^R(P^R-P^A)W^A.
$$

Here the products use full spectra at the same real frequency, with
$W^A=W^{R\dagger}$. Recover the positive-time $\bar W^<$ by a causal
Cauchy/Hilbert projection of $\widehat W^<$; replacing the full spectrum in
the product by $\bar P^<$ is incorrect. For the convention
$X(\tau)=\int d\omega\,e^{-i\omega\tau}\widehat X(\omega)/(2\pi)$,
the projection is
$\bar X(z)=i\int d\omega\,\widehat X(\omega)/[2\pi(z-\omega)]$,
with $\operatorname{Im}z>0$. Apply each declared regulator once: damping a
spectrum and adding the same $i\eta$ again changes the linewidth.

When $[H_s,\rho]\ne0$, the exact anti-adjoint identity exchanges both
time endpoints and therefore the endpoint density. Extending the frozen
positive-lag MGKBA line into a stationary spectrum is an additional closure;
it is not exact two-time RPA and does not imply passive response or positive
noise. Arbitrary coherences and population inversion need not satisfy the
current passive constructor's assumptions.

The joint representation must retain noise poles absent from $W_c^R$.
For example, $\rho=fI$, $0<f<1$, gives $P^R=0$ because all occupation
differences vanish, whereas $P^<$ has transition noise proportional to
$f(1-f)$. Thus $W^R=v$, $W_c^R=0$, but $\widehat W^<=v\widehat P^<v\ne0$.
A bank inferred only from retarded poles loses this noise. The CPU gates
include this counterexample, direct-frequency causal-projection agreement,
repeated poles, full-matrix endpoint ordering, and bare-bubble equilibrium
Bose residue weights. The last test is not a validation of screened FDT;
the finite-lag screened model has the known failure described below.

`tdagw.keldysh_rational` is the dense host reference for the algebra after
$P^<$ and $W^R$ have been supplied: it composes plain state-space arrays,
forms the sharp transfer, and performs the causal split by ordered complex
Schur decomposition plus a Sylvester solve. Its CPU gates compare the result
with the direct real-frequency Cauchy integral, exercise a repeated pole, and
retain the $\rho=fI$ noise pole when $W_c^R=0$. It refuses a pole on the real
axis until the caller declares a positive finite lag decay.

The production snapshot modules use a fixed Coulomb factor
$v_q\simeq F_qF_q^\dagger$ of declared `collision_density_rank`. In its
coordinates, $\widetilde P=F_q^\dagger P F_q$ and the bare interaction is the
identity. Centroid wavefunctions and $v_q$ remain distributed; a projected
band-pair block is streamed per q. Frozen bands and all active coherences
remain in both bubbles. A bounded full-block Loewner pencil uses both $P^<$
and $P^>$ at finite complex supports. Its stable modal candidates define a
causal basis; all matrix entries of both targets are refitted on that basis.
This is a new constrained fit, not a post-hoc shift of unstable poles. The
declared pencil-memory guard and final order bound are checked explicitly.
Retarded feedback and the
exact rational causal projection then produce $W_c^R,W^<$, retaining general
signed/complex residues, noise-only directions and the lesser $1/z$ tail.
The self-energy factors one exact common union realization for response and
noise; greater amplitudes are the sum of their matching outputs on that bank.
Independent held-out checks certify both bubbles, the screened response and
the dressed full-frequency noise. Unstable or unresolved poles refuse.
This reduces the joint polarization before the screening algebra rather than
fitting the screened retarded function alone.

Joint screening uses the bare Hartree/Fock increment $\Delta h_{\rm HF}$,
not the reference screened-exchange kernel. With `collision_hamiltonian = hf`
the coherent fixed point is exactly the specified projected-model closure,
$H^s=h_{\rm HF}^{\rm eq}+\Delta h_{\rm HF}+M_H[\rho,H^s]$.
The authenticated kinetic/ionic plus equilibrium Hartree and Fock matrices
provide $h_{\rm HF}^{\rm eq}$. A DFT-prepared density need not commute with
this Hamiltonian or be a stationary collision state.
The explicit `reference` alternative uses
$H^s=\mathrm{diag}(e_{\rm ref})+\Delta h_{\rm HF}+
M_H[\rho,H^s]-M_H^{\rm eq}$ for comparisons anchored to the old reference.
It is a different effective-one-body model, not a claim of absolute HF/GW
self-consistency of DFT. Neither joint convention subtracts a static reduced-W
increment; doing so against a different full screened-exchange kernel would
leave an unintended density-dependent term.

The separate controls are density rank, rational order/support count,
fit-support height, collision regularization, and the declared exponential
finite lag decay of the lag kernels (historical key `collision_adiabatic_ev`).
Active `joint` and `joint_frozen` propagation requires an explicit
`collision_statistics` selection; the default `unspecified` refuses before
GW setup. `finite_lag` acknowledges the earlier statistical model, not a
validated physical adiabatic limit. Its screened equilibrium FDT is known
not to hold in general, even when this decay tends to zero. The separate
`lossless_bath` choice below declares collective statistics directly; it
does not implement physical adiabatic preparation of arbitrary coherent
states.

An exact scalar counterexample needs no rational fit. Take zero-temperature
bare transition functions
$P^<(z)=g/(z+\Delta+i\gamma)$ and
$P^>(z)=g/(z-\Delta+i\gamma)$, with $v=1$ and positive $g,\Delta$.
Then $P^R=P^>-P^<$ and
$W^R=[(z+i\gamma)^2-\Delta^2]/[(z+i\gamma)^2-\Omega^2]$,
where $\Omega^2=\Delta^2+2g\Delta$. The implemented statistical construction
$W^<=\mathcal C_-[W^R(P^<-P^{<\sharp})W^{R\sharp}]$ has a
positive-frequency lower-pole residue

$$
r_+(\gamma)=\frac{g(\Omega-\Delta)(\Omega-\Delta-2i\gamma)}
 {4\Omega(\Omega-i\gamma)}
\ \longrightarrow\ \frac{g(\Omega-\Delta)^2}{4\Omega^2}>0.
$$

Equilibrium $T=0$ FDT requires zero positive-frequency lesser weight.
For $\Delta=1,g=1/2$ the nonzero limit is $0.0107233047034$;
the exact state-space regression checks both $\gamma=10^{-3}$ and $10^{-5}$.
Off-resonant lag-broadened bare noise is amplified at the collective poles,
so sending $\gamma$ to zero is a nonuniform statistical limit. This is a
known model failure, not fit error or insufficient numerical convergence.
At finite decay the supplied noise defines the stationary model; in a
lossless physical treatment collective occupations additionally require
initial correlations/switch-on information. No equilibrium or nonequilibrium
statistical shortcut inferred solely from retarded $W$ is implemented.
Subtracting the equilibrium collision term does not restore screened FDT.

##### Statistical preparation: resolved references and remaining closure

The counterexample above is a failure of an **equilibrium interpretation**,
not a proof that its noise cannot describe any preparation. A scalar RPA
oscillator makes the missing choice explicit. In units $\hbar=k_B=1$, set

$$
H_{\rm RPA}=\tfrac12p^2+\tfrac12\Omega^2q^2,\qquad
\Omega^2=\Delta^2+2g\Delta,\qquad Q=\sqrt{2g\Delta}\,q.
$$

Its positive-frequency response residue is $R=g\Delta/\Omega$. Every
stationary Gaussian state with occupation $N\ge0$ has

$$
W_c^R(z)=\frac{R}{z-\Omega}-\frac{R}{z+\Omega},\qquad
\bar W^<(z)=\frac{NR}{z-\Omega}+\frac{(N+1)R}{z+\Omega}.
$$

These are lossless functions evaluated for $\operatorname{Im}z>0$; no
arbitrary decay selects $N$. They obey $\bar W^>-\bar W^<=W_c^R$ for
every $N$, so that component identity does not specify the statistics.
Three distinct preparations give distinct answers:

* A correlated Gibbs state has $N=n_B(\beta\Omega)$, including $N=0$
  for the interacting ground state. It satisfies screened equilibrium FDT.
* An isolated, gapped adiabatic switch from a bare thermal oscillator carries
  $N=n_B(\beta\Delta)$ to the final mode. It gives the ground state at
  zero temperature, but generally not the Gibbs state at the original finite
  temperature. This finite-temperature distinction also occurs in
  [GKBA initial-state preparation](https://arxiv.org/html/1806.05639v1#S5).
* A sudden switch from the bare ground state, followed by dephasing of its
  anomalous covariance, has
  $N_{\rm quench}=(\Omega-\Delta)^2/(4\Omega\Delta)$.
  Consequently $RN_{\rm quench}=r_+(0)$ above. The same occupation is
  selected by a weak local damping/noise model tied to the bare oscillator.
  This equality is checked for this scalar example; it is not an equivalence
  theorem for arbitrary matrix or coherent snapshots.

The corresponding stable multi-mode reference uses
$H=\tfrac12p^Tp+\tfrac12q^TVq$, with $V=O\Omega^2O^T\succ0$.
Its symmetrized Gibbs covariance is

$$
S_\beta=\begin{pmatrix}
O\,\operatorname{diag}[(n_B(\beta\Omega)+1/2)/\Omega]O^T&0\\
0&O\,\operatorname{diag}[(n_B(\beta\Omega)+1/2)\Omega]O^T
\end{pmatrix}.
$$

It satisfies both $AS_\beta+S_\beta A^T=0$ and
$S_\beta+iJ/2\succeq0$, where
$A=\left(\begin{smallmatrix}0&I\\-V&0\end{smallmatrix}\right)$
and $J=\left(\begin{smallmatrix}0&I\\-I&0\end{smallmatrix}\right)$.
The small CPU reference checks these conditions, the microscopic Dyson
response for noncommuting two-channel couplings, residue KMS, and a numerical
adiabatic ramp. It specifies a preparation, rather than solving a Lyapunov
equation with an unspecified or bare diffusion matrix and calling its result
thermal. It does not cover unstable, zero-frequency or inverted RPA modes.

**A finite-width thermal reference.** If a bath model is intended instead
of lossless preparation, its fluctuation spectrum must also be specified.
For a genuine thermal reference it obeys

$$
\widehat P^<(\omega)=n_B(\beta\omega)[P^R(\omega)-P^A(\omega)].
$$

The matrix Dyson identity then implies screened FDT at the same real
frequency, including full local-field structure. Broadening transition
residues with their **bare-frequency** Bose weights is not this equation.
For commuting, fractional electronic populations one possible explicit
nonequilibrium bath model assigns each transition $i\to j$, $\Delta>0$,
the inverse temperature
$\beta_{ij}=\log[f_i(1-f_j)/(f_j(1-f_i))]/\Delta$ and applies the
frequency-dependent Bose factor to that transition's response. At thermal
Fermi occupations all these temperatures coincide. The equal-occupation
limit must be taken on the noise product, not by dividing by
$f_i-f_j$: finite fluctuation noise survives when the response vanishes.
Inversions give negative pair temperatures and require an independent
screened-stability check. This is a restricted bath model, not a derivation
for the full coherent density matrix, and is not wired into propagation.
At finite width its Bose/zero-temperature frequency factors are not in
general finite rational functions; a production pole representation would
need separately certified response **and** noise approximation.

**Why an equilibrium anchor alone is insufficient.** Replacing the
equilibrium noise by KMS noise and adding the old
$\delta\widehat P^<=\widehat P^<[\rho]-\widehat P^<[\rho_{\rm eq}]$
does restore equilibrium FDT algebraically, but need not define a positive
fluctuation spectrum even for diagonal populations. For a two-level system
with $f_{\rm low}=1-p$, $f_{\rm high}=p$, the proposed effective lesser
noise at $T=0$ and $\omega>0$ is proportional to

$$
2g\gamma\left[
\frac{p^2}{(\omega-\Delta)^2+\gamma^2}
+\frac{-2p+p^2}{(\omega+\Delta)^2+\gamma^2}\right].
$$

It is negative for arbitrarily small positive $p$ at fixed off-resonant
$\omega$. Dressing it by $W^R$ and $W^A$ cannot repair this scalar sign.
The missing correlated statistical response appears already at first order;
this reference subtraction is therefore not adopted as a physical fix.

**Coherences require a separate approximation decision.** A stationary
quasifree state of the frozen Hermitian $H$ requires $[H,\rho]=0$;
coherences within exactly degenerate subspaces are allowed. The upper-endpoint
line remains a defined approximation when this fails, but its stationary
Fourier extension need not be a positive-type correlation kernel. For
$H=\operatorname{diag}(0,\Delta)$ and
$\rho=\left(\begin{smallmatrix}1/2&c\\c&1/2\end{smallmatrix}\right)$,
its midpoint-frequency spectral determinant is nonnegative only if
$|c|\le\gamma/\sqrt{4\gamma^2+\Delta^2}$. The physical pure state
$c=1/2$ violates this condition at every finite $\gamma$ when $\Delta>0$.
Changing only collective occupations or imposing equilibrium FDT cannot
make that arbitrary-coherence stationary reconstruction exact.

A coherent alternative retains the **two** frozen time endpoints,
$g^<(t,t')=i\,e^{-iH(t-T)}\rho(T)e^{iH(t'-T)}$, and constructs screening
on an internal finite contour. With a declared virtual preparation time,
initial fluctuation covariance and switching profile, this is a snapshot
calculation: it need not access physical history or propagate another
physical state. A Gaussian reset plus quench, however, is the quench
preparation above, not correlated equilibrium. An equilibrium/correlated
preparation must be supplied explicitly and the internal window/switching
dependence converged. Silently discarding nondegenerate coherences in the
screening bath would instead be a different, secular-screening approximation.
Neither change has been made to the current runtime.

**Constructive two-endpoint reference (pure coherent kicks only).** The CPU
prototype starts from a correlated quasiboson RPA reference covariance
$C_{\rm ref}$, not a Wick-noise source alone. For equal-rank projectors
$P_0$ and $P=\rho$, one explicit local preparation convention is the direct
polar rotation

$$
B=PP_0+(I-P)(I-P_0),\qquad U_K=B(B^\dagger B)^{-1/2},\qquad
C_P=\mathcal R(U_K)C_{\rm ref}\mathcal R(U_K)^\dagger.
$$

Here $\mathcal R$ is the induced action on the fluctuation operators.
Set the auxiliary anchor $t_0=T$, $\rho(t_0)=P$, and assign $C_P$ there;
internal times can be integrated backwards from that anchor. A different
preparation endpoint must carry the consistently transported density and
covariance, not the current $C_P$ relabelled at an unrelated time.
The map refuses a singular overlap (a principal angle of $90^\circ$).
It is covariant under a simultaneous change of working basis, but is a
**declared preparation**: other unitaries with the same $UP_0U^\dagger=P$
can rotate $C_{\rm ref}$ differently. The density does not determine which
physical kick occurred. This map does not prescribe mixed/population-changing
states.

The smallest reference uses $H=\mathbf h\cdot\boldsymbol\sigma$,
$\rho=(I+\mathbf r\cdot\boldsymbol\sigma)/2$, a density vertex
$Q=\mathbf v\cdot\boldsymbol\sigma$, and interaction strength $\kappa$.
For the prescribed frozen background $\dot{\mathbf r}=2\mathbf h\times\mathbf r$,
the linearized ring fluctuation evolves with

$$
\dot F(t,s)=L(t)F(t,s),\quad F(s,s)=I,\qquad
L(t)=2[\mathbf h]_\times+
2\kappa(\mathbf v\times\mathbf r(t))\mathbf v^T,
$$

$$
J(t)=-2i[\mathbf r(t)]_\times,\qquad
LJ+JL^T=\dot J,\qquad
C(t,s)=F(t,t_0)C_PF(s,t_0)^T.
$$

Consequently $F(t,t_0)J(t_0)F(t,t_0)^T=J(t)$, and a positive
$C_P$ gives a positive block kernel over **both** time endpoints. For
this real Hermitian fluctuation basis,
$C_{ij}(t,s)=\langle\delta s_i(t)\delta s_j(s)\rangle$;
the lesser density kernel contracts the reversed ordering
$-i\kappa^2\mathbf v^TC(s,t)\mathbf v$. For
$\mathbf r_0=-\hat z$, $H=\Delta\sigma_z/2$,
$Q=\sqrt g\,\sigma_x$, $\kappa=1$, the correlated vacuum has transverse
block $\left(\begin{smallmatrix}\Delta/\Omega&-i\\i&\Omega/\Delta\end{smallmatrix}\right)$
and zero longitudinal variance. Its lesser kernel is
$-i(g\Delta/\Omega)e^{+i\Omega(t-s)}$, with no spurious positive-frequency
lesser weight. A coherent kick makes the statistical kernel nonstationary,
even in a case where the contracted retarded response remains stationary.
Independent ODE and time-discrete Dyson/Volterra constructions converge to
the same retarded kernel; the CPU test checks their step refinement.

This is **quasiboson** covariance positivity. In the two-level example its
squeezed variance $C_{yy}=\Omega/\Delta>1$ is not the exact finite-fermion
Pauli covariance at the same pure Slater density ($\sigma_y^2=I$).
The RPA reference neglects that fermionic correlation/depletion consistency;
no exact many-body representability claim is made. In a finite-time Keldysh
formulation $C_P$ supplies an explicit correlated boundary/homogeneous term.
Keeping only a bare Wick lesser bubble would put back the quench preparation.
Nor may the resulting $C(t,s)$ be collapsed into the old stationary
frequency-only screening algebra. An endpoint collision can instead integrate
the anchored $\Sigma^{</>}(T,T-\tau)$ directly with its column phases; its
finite internal window and numerical representation still need validation.

These references do not certify a full-coherence, nonequilibrium rho-only
statistical closure. The explicitly secular screening approximation below
provides a narrower implementation choice. Bosonic covariance positivity
and the separate nonsecular electronic collision positivity problem must
both be assessed before interpreting damping in a propagated trajectory.

##### Retarded-only equilibrium reference {#retarded-reference}

`collision_statistics = "retarded_reference"` is an explicitly approximate
equilibrium-like GW member. At each instantaneous Hamiltonian snapshot it
uses the complete density matrix in the ordered retarded bubble
$P^R=\bar P^>-\bar P^<$ and screens
$W^R=(I-P^R)^{-1}$ in projected Coulomb coordinates. Only this response is
fitted and independently checked. Screening does not pinch the density.
The input response has the declared finite lag decay
`collision_adiabatic_ev`; collision evaluation uses its separate $\eta$.

Within each physical refresh's Hamiltonian fixed-point solve, the first
current polarization fit chooses numerical state-space matrices $A,B$.
Every subsequent iterate resamples the current full-density $P^R$ and
refits only its output matrix $C$, so $P^R=C(zI-A)^{-1}B$. Dyson feedback
and all retarded-reference self-energy branches are rebuilt at every
iterate: neither $W$ nor its collective poles are frozen. Self-inverse q
uses a fixed mirrored block basis, with no repeated rank selection or
compression inside that solve. Independent current polarization and
screened-response checks remain mandatory; a failed fixed-basis check
refuses the solve without replacing the basis inside Anderson history.
The numerical basis is discarded at the next physical refresh. An
iterative absolute-HF cold solve has its own basis; a one-shot
reference-anchored equilibrium fit is unchanged. This avoids a changing
polarization approximation introducing a numerical floor into a tighter
Hamiltonian residual. Refused snapshots retain their scalar unscaled
residual history for diagnosis; the physical tolerance is unchanged.

For the causal pole expansion $W_c^R(z)=\sum_\ell R_\ell/(z-p_\ell)$,
the self-energy uses the zero-temperature reference branches

$$
B^-_\ell=-\theta(-\operatorname{Re}p_\ell)R_\ell,\qquad
B^+_\ell=\theta(\operatorname{Re}p_\ell)R_\ell,\qquad
\theta(0)=\tfrac12.
$$

Thus the internal hole line carries $\rho_{mn}B^-_\ell$ and the particle
line $(I-\rho)_{mn}B^+_\ell$, each with denominator
$E_b-e_n-p_\ell+i\eta$ at external column $b$. The complete complex
matrices enter Eq. (8): the Hermitian part contributes to the instantaneous
Hamiltonian, and the anti-Hermitian/injection terms define the collision.
No diagonal-density, diagonal-self-energy or real-self-energy replacement
is made. For a usual equilibrium pair of poles $\pm\Omega$ with residues
$\pm R$, these are the standard empty-boson particle/hole GW branches.

This branch choice is a reference ansatz for computing $\Sigma$ from
$W^R$, not a reconstruction of exact nonequilibrium lesser fluctuations.
There is no independent noise fit, bath-temperature solve, FDT test or
noise-positivity admission gate. Signed and complex residues are retained.
Fluctuations absent from the retarded response are intentionally absent
from this approximation: for example, $P^R=0$ gives $W_c^R=0$ and no
correlation self-energy from this member, even when fractional occupations
would carry noise in a fuller nonequilibrium treatment. Hartree/Fock and
the electronic lines still use the full density.

The retarded fit must reproduce held-out response samples. Its bare
polarization retains the declared lower-half-plane transition poles.
Causality of the feedback response does not require BIBO stability: a
positive-lag kernel may grow as $e^{\operatorname{Im}p_\ell\tau}$.
For this reference member, the self-energy integral is admitted only when
$\eta>\max_\ell\operatorname{Im}p_\ell$, so its explicit
$e^{-\eta\tau}$ factor makes the integral converge. Receipts report the
growth bound and positive evaluation-height margin; poles are never moved.
Supports interpreted as Laplace samples must also lie above this growth
bound. This finite-memory prescription does not assert a stationary
Fourier spectrum for a growing response. Distinct
q/$-q$ responses are paired algebraically, and self-inverse-q polarization
fits obey their crossing relation before Dyson feedback. The symmetric
zero-frequency branch convention preserves this pairing. Frozen and
updated controls use the same reference branch rule. Number drift and
Pauli bounds remain measured properties of the electronic propagation;
this approximation makes no general complete-positivity claim. The
separate nonequilibrium statistical constructions below remain research
alternatives and are not prerequisites for this reference calculation.

##### Lossless transition-bath prescription {#lossless-transition-bath}

`collision_statistics = "lossless_bath"` declares a stationary, lossless
screening bath at each snapshot. This is an additional approximation: only
the **screening** density is pinched into the instantaneous Hamiltonian's
spectral subspaces,

$$
\rho^{\rm bath}=\sum_E\Pi_E\rho\Pi_E.
$$

Within an exactly degenerate subspace it may be diagonalized without
changing the Hamiltonian; off-diagonal entries between different energies
are excluded from both response and statistical screening. The propagated
density, Hartree/Fock update, internal electronic lines and column-sampled
MGKBA collision retain the full density matrix. This is therefore not a
repair that preserves the earlier arbitrary-coherence screening bubble.
The discarded norm must be reported so its size can be compared with the
frozen/updated screening difference. Screening occupations outside $[0,1]$
by at most $10^{-12}$ are bounded only to make their logarithms well defined;
the correction is recorded, and larger violations refuse. This numerical
domain correction does not modify the propagated density or establish
electronic Pauli bounds.

For each ordered transition $j=(k,b; k-q,d)$, write
$e_j=E_{bk}-E_{d,k-q}$, $d_j=f_{d,k-q}-f_{bk}$, and let $v_j$ denote its
projected Coulomb vertex, including the square root of the k/spin weight.
The screening bath resolves transition gaps only to $10^{-12}$ Ry:
$\bar e_j=0$ when $|e_j|\le10^{-12}$ Ry, and $\bar e_j=e_j$ otherwise.
This is a declared statistical approximation, so a tiny computed splitting
does not silently select an infinite positive or negative transition
temperature. Receipts record the count and maximum gap adjustment.
Hamiltonian and electronic self-energy energies are unchanged; held-out
response checks still compare the final bank with the original gaps.
For resolved nonzero gaps the lossless projected polarization and pair
temperature are

$$
P_f^R(z)=\sum_{j:\bar e_j\ne0}\frac{d_jv_jv_j^\dagger}{z-\bar e_j},\qquad
\beta_j=\frac1{\bar e_j}\log\frac{(1-f_{bk})f_{d,k-q}}
 {f_{bk}(1-f_{d,k-q})}.
$$

The occupations specify **transition reservoir** temperatures, not a single
temperature fitted to the density. For populations that are Fermi--Dirac
on the resolved screening spectrum, all finite-gap $\beta_j=\beta$ and
degenerate levels have equal populations. Arbitrary occupation differences
at original tiny gaps are not such a thermal state after gap resolution.
Inverted transitions retain negative $\beta_j$ and gain.
The latter is a finite-level transition prescription, not a thermal state
of an unbounded boson at negative temperature.

Let the screened correlation response have distinct nonzero real poles
$\lambda$ and Hermitian residues $R_\lambda$. The lesser and greater
residues are prescribed by

$$
L_\lambda=R_\lambda S_\lambda R_\lambda,\qquad
G_\lambda=L_\lambda+R_\lambda,\qquad
S_{\lambda,f}=\sum_{j:\bar e_j\ne0}\frac{d_j n_B(\beta_j\lambda)}
 {(\lambda-\bar e_j)^2}v_jv_j^\dagger. \tag{8f}
$$

For a bath with only resolved finite-gap transitions,
$S_\lambda=S_{\lambda,f}$; the degenerate-reservoir term is specified below.

This is the weak colored-transition-bath pole prescription. For an
isolated collective pole it follows by giving the input transitions a
common small width $\gamma$: the off-resonant source is
$2\gamma S_\lambda+o(\gamma)$, and the dressed squared pole yields
$2\gamma R_\lambda S_\lambda R_\lambda/
[(\omega-\lambda)^2+\gamma^2]$. The declaration takes this pole limit
before evaluating the electronic collision. It does not assert that the
finite-width input source is positive for arbitrary complex vertices or
that a finite-width rational bank obeys exact frequency-by-frequency FDT.

Thermal correctness is a matrix identity. The residue of Dyson feedback
satisfies

$$
R_\lambda[-\partial_zP^R(\lambda)]R_\lambda=R_\lambda.
$$

Consequently a common $\beta$ on the resolved screening model gives
$L_\lambda=n_B(\beta\lambda)R_\lambda$ and
$G_\lambda=[n_B(\beta\lambda)+1]R_\lambda$ for the **screened** poles.
At zero temperature the positive-frequency lesser residues vanish,
including the scalar example that gives the spurious $0.0107233047034$
weight with bare Lorentzian noise. This is a lossless residue KMS/FDT
statement. A subsequently applied collision evaluation width is a
separate approximation. `collision_adiabatic_ev` does not enter this
lossless bank and is recorded as unused; the collision evaluation uses its
own declared regularization.

The production reduction must preserve that same identity. On a signed
transition branch, take $s=\operatorname{sign}d_j$,
$C_j=\sqrt{|d_j|}v_j^\dagger$, an orthonormal Krylov basis $Q$ for the
diagonal transition energies, $D_Q=Q^\dagger DQ$ and $C_Q=Q^\dagger C$.
The reduced response is
$sC_Q^\dagger(z-D_Q)^{-1}C_Q$. Its bath source is projected on the
**same** subspace:

$$
S_{\lambda,Q}=sC_Q^\dagger(\lambda-D_Q)^{-1}
 Q^\dagger\operatorname{diag}[n_B(\beta_j\lambda)]Q
 (\lambda-D_Q)^{-1}C_Q.
$$

Using the unreduced transition derivative with approximate screened poles
would break thermal normalization. This signed Hermitian reduction keeps
bare poles real; screening stability is checked after feedback. Arbitrary
complex poles may not be projected onto the real axis.

An optional preliminary Galerkin projection groups transitions into energy
bins before the Krylov stage. For a rank-one branch with coupling $c_j$,
the normalized vector in a bin is $Q_j=c_j/\sqrt{\sum|c_j|^2}$, its energy
is $\sum|c_j|^2e_j/\sum|c_j|^2$, and its colored occupation at a collective
pole is $\sum|c_j|^2 n_B(\beta_j\lambda)/\sum|c_j|^2$.
Averaging $\beta_j$ before applying $n_B$ would change the prescription.
For a matrix coupling, the local orthonormal basis projects the energy,
coupling and the full matrix $Q^\dagger\operatorname{diag}(n_B)Q$.
Composing this projection with Krylov preserves the same-subspace thermal
identity and avoids an all-transition by final-order basis. Held-out
microscopic response checks certify the complete projection, including
the binning approximation.

Equal occupations are handled before division: as $f_b,f_d\to f$,
$d_j n_B(\beta_j\lambda)\to f(1-f)e_j/\lambda$. Transitions with
$d_j=0$ therefore require their own noise representation. They contribute
this continuous limit to $S_\lambda$ **and** carry bare-pole noise. For a
noise-only spectral residue $F_e=\sum_{j:e_j=e}f(1-f)v_jv_j^\dagger$,
the latter has screened lesser and greater residue
$W^R(e)F_eW^R(e)^\dagger$. These are separate peak families of the weak
limit, so keeping only one loses fluctuations. In particular, when
$\rho=fI$, $W_c^R=0$ while both noise channels survive. A collective pole
coincident with a coupled noise-only bare pole can make this limit
singular; it needs an explicit collision/coincidence gate rather than a
small denominator replacement.

Resolved zero gaps have two explicitly different statistical preparations.
Writing $a_j=f_{bk}(1-f_{d,k-q})$, aggregate them as

$$
D_0=\sum_{\bar e_j=0}d_jv_jv_j^\dagger,\qquad
N_{\rm res}=\sum_{\bar e_j=0,\ d_j\ne0}a_jv_jv_j^\dagger,\qquad
N_{\rm static}=\sum_{\bar e_j=0,\ d_j=0}f_j(1-f_j)v_jv_j^\dagger.
$$

The response is $P^R=P_f^R+D_0/z$. Unequal-population degenerate
transitions are declared weak shot-noise reservoirs: their lesser input
has $2\gamma a_jv_jv_j^\dagger/(\omega^2+\gamma^2)$, with greater
coefficient $a_j+d_j=(1-f_{bk})f_{d,k-q}$. Both coefficients are
nonnegative, and the commutator is preserved. Their nonzero collective
lesser contribution is $R_\lambda N_{\rm res}R_\lambda/\lambda^2$;
thus $S_\lambda=S_{\lambda,f}+N_{\rm res}/\lambda^2$.
This preparation does not infer a temperature by dividing by a zero gap.

Equal-population zero-gap transitions instead retain **exactly static**
Wick covariance, a literal zero-frequency noise pole. They have no
collective-tail contribution. Treating this static covariance as the
previous weak Lorentzian reservoir would add such tails and break finite-T
thermal residue KMS. The two preparations are distinguished before taking
limits; the zero-gap, equal-population and weak-width limits do not commute.
For a thermal state of the resolved model there are no unequal-population
zero-gap channels, so the common-$\beta$ screened-pole KMS result remains
valid, including its zero-temperature limit.

To retain zero-frequency noise after response cancellations, let the
columns of $N$ span $\ker D_0$. The zero-frequency screened limit is the
Schur-complement expression

$$
W_0=N[N^\dagger(I-P_f^R(0))N]^{-1}N^\dagger,\qquad
L_0=G_0=W_0(N_{\rm res}+N_{\rm static})W_0^\dagger.
$$

For full-rank $D_0$, $W_0=0$. For $D_0=0$, this retains ordinary screened
static noise even when individual response contributions cancel. Signed
eigenfactors of the aggregate $D_0$ supply its response; keeping separate
canceling zero-transition realizations would create spurious dark/Jordan
states. A singular restricted inverse or a genuine unresolved collective
zero mode refuses. The reported numerical rank tolerance only removes
certified roundoff of the aggregate response.

Each admitted pole bank must pass full-matrix lesser/greater residue,
component identity and q/$-q$ reciprocity checks, including retained
noise-only poles. Under the paired transition map
$(e,d,v)\mapsto(-e,-d,v^*)$, $\beta$ is unchanged and
$n_B(-x)=-1-n_B(x)$. Thus
$R_{-q,-\lambda}=-R_{q,\lambda}^*$ and
$S_{-q,-\lambda}=[S_{q,\lambda}-\partial_zP_q^R(\lambda)]^*$
give $L_{-q,-\lambda}=G_{q,\lambda}^*$. A reduced calculation needs
paired subspaces or an independent check of this identity; separate
accurate response fits alone do not establish noise reciprocity.
The degenerate reservoir has the same crossing because reversing a
transition sends $d\mapsto-d$ and $a\mapsto a+d$.
The runtime derives one member of a distinct q/$-q$ pair algebraically
from the representative and checks its response against the actual partner
transitions. At a self-inverse q, it explicitly averages the screened bank
with its crossing partner:

$$
W_{c,s}=\tfrac12(W_c-\mathcal M W_c),\qquad
\bar W_s^<=\tfrac12[\bar W^<+\mathcal M(W_c+\bar W^<)],\qquad
\mathcal M X(z)=-\operatorname{conj}X(-\operatorname{conj}z).
$$

This is a convex mixture of two paired screened bath approximations.
It preserves positive lesser/greater residue matrices and thermal residue
KMS by linearity, and enforces crossing exactly. Its final response need
not be the Dyson response of the original compressed polarization; the
actual microscopic held-out response check is therefore repeated on the
mixed bank. Derivative normalization refers to its constituent reduced
Dyson banks, not a claimed single-polarization identity for the mixture.
Nonthermal baths are not automatically positive after
the projection; $L_\lambda\succeq0$ and $G_\lambda\succeq0$ must be
checked, and unstable or unresolved poles refused. These bath checks do
not prove positivity of the nonsecular electronic collision operator.
The electronic number residual, both gain/loss boundary matrices and
the propagated density eigenvalues remain independent acceptance checks;
no clipping or Pauli-bound guarantee is implied.

`snapshot_collision.q_sigma_operators` evaluates the same ISDF
product in projected vertices, with column energy $E_b$ and internal phase
$e_n$, and admits a general biorthogonal pole expansion only after checking
its transfer reconstruction. Frozen states enter the coherent self-energy;
real collision destinations remain the active window.
This small projected executor uses direct momentum sums on the host, not the
large-grid FFT self-energy executor. It streams q and bounds k/pole contraction
temporaries, but no large-grid scaling claim follows from this implementation.

### 1.6 The active space: band window or disentangled subspace (proposed) {#active-space}

The split refresh of §1.5 uses the window as the active space of the
intermediate-band sum too: with $W$ frozen only the window's own intermediate
states change, so a refresh sweeps them alone, and the frozen bands' part is
the t0 one. With refreshed screening the frozen part changes with $W$ for every
band; restricting its change to the bands next to the window
(`collision_frozen_bands`) keeps the rates (16 + 16 bands: 2.8×10⁻³ of their
maximum, the rule tolerance) but not $\mathrm{Re}\,\Sigma$ (81 meV, 2.4 % of the
QP gap, at a 5 % carrier transfer): the screened exchange of every occupied band
responds to $\delta W(0)$.

$A$ is a band-index range. Where a band of other character enters $A$'s
energy range in part of the zone, the window holds that character at those $k$
only, and one Bloch character moves between $G_{\rm frozen}$ and
$G_{\rm active}$ across the zone; $\delta\chi_0$ and the $\Delta\Sigma$ basis are
then not smooth in $k$. The alternative is a disentangled subspace
(Souza–Marzari–Vanderbilt) of an outer window $O\supset A$ with a frozen
inner window $I$:

$$
\tilde w_{\alpha k}=\sum_{n\in O}\psi_{nk}V_{k,n\alpha},\qquad
V_k^\dagger V_k=\mathbb 1_{N_w},\qquad
\{\psi_{nk}\}_{n\in I}\subset\mathrm{span}\{\tilde w_{\alpha k}\}, \tag{9}
$$

with $N_w=56$ for CrI3 (20 Cr-3d + 36 I-5p spin orbitals, the present window
size).

Unchanged: the products $\tilde w_\alpha\tilde w_\beta^*$ lie in the span of
the $O\times O$ band products, so a $\zeta$ fitted over $O$ represents them;
the centroid values rotate as $\psi(r_\mu)V$; $W$ in $\mu$ space is untouched;
every contraction of §1.2–1.4 takes any orthonormal basis.

Changed:

* $P_k=V_kV_k^\dagger$ commutes with $H^{\rm QP}$ only inside $I$. The active
  Hamiltonian $V^\dagger\mathrm{diag}(\varepsilon_O)V$ is not diagonal, and its
  eigenvalues differ from the band energies outside $I$; the field-free $P$–$Q$
  block is dropped, at the level at which the field coupling to frozen bands
  is dropped now.
* $G_{\rm frozen}=G_{\rm eq}-PG_{\rm eq}P$ keeps the cross terms
  $PG_{\rm eq}Q+QG_{\rm eq}P$, frozen at equilibrium; they vanish for the bands
  inside $I$. $G_{\rm eq}$ is still composed from every band (Eq. 5), and
  $\delta G=G_S[\rho(t)]-G_S[\rho^{\rm eq}_S]$ with
  $\rho^{\rm eq}_S=V^\dagger fV$ keeps $\Delta\Sigma[\rho^{\rm eq}]=0$ exactly.
* Inputs over $O$. $V_k$ on the TD grid in the gauge of the TD states
  (htransform's, not the DFT states of a fine NSCF such as run 517). By
  projection only: the leading $N_w$ eigenvectors of the Löwdin projector
  $\langle\psi_n|P_{pd}|\psi_m\rangle_{n,m\in O}$ with $I$ enforced, a band
  operator that `bandstructure.orbital.band_operators` forms on the parents
  (channel table) and `interpolate_band_operator` carries onto htransform
  states. The SMV minimization needs the overlaps $M_{mn}(k,b)$ as well. The
  centroid values carry no inner products, so $V$ cannot come from them.
  $O$ must lie inside htransform's fitted band range; $\zeta$ and the
  downfolded $W$ over $O$ (DFOLD's `w88_144` covers $A$ only); QP energies
  over $O$. Dipoles: $v$ over $O$ rotated, $r_{ij}$ re-derived in the
  eigenbasis of the active Hamiltonian with the near-degeneracy mask.
* Validation: BSE ≡ TD in linear response (§2) and the §6.1 identity, repeated
  in the $S$ basis.

**Measured for CrI3** (run DEV/835; DFT 30×30, 200 bands, Löwdin
projections of `projwfc.x`). $A=[88,144)$ is an isolated group at every $k$:
global gaps 7.08 eV below and 1.50 eV above (k-local 143|144 gap ≥ 1.52 eV,
smallest at Γ). Every state of $A$ has Cr-3d + I-5p weight ≥ 0.742 (bands
92–143 ≥ 0.911); every band outside has ≤ 0.221. No band of other character
enters $A$ anywhere in the zone, so a Wannier construction for this group
needs no disentanglement and spans $A$. The projection-only p–d subspace
differs from $A$ by $d^2=56-\sum_is_i^2=1.22$–$1.40$ (outer window
$[88,200)$). Of this, 0.91 lies in the four Cr-4s(+I-5s)–I-5p σ directions
(cosines 0.85–0.93): bonding in bands 88–91, antibonding in bands 144–149. The
band-edge states (124–133) change active weight by ≤ 2.0 %. The partial-zone
hazard is the QP order at the upper edge. At Γ, GW lifts band 143 by 1.93 eV
and band 144 by 0.46 eV (eqp1, $N_\mu$ 9000), which closes the 1.52 eV
separation to 55 meV; eqp0 swaps up to four states at 8 of 10 coarse $k$.
This was checked on the 8×8 eqp grid only. For CrI3 the band window stays;
the QP-order margins at both edges on the TD grid belong in the run's gate.

## 2. The static limit is the present model {#static-limit}

With $W$ frozen at $W_0(\omega=0)$: $\Sigma^{SX}[\rho]=-\mathcal W[W_0](\rho_{\rm tot})$
is linear in $\rho$ for **any** basis $U$, because $G(0^-)=\rho$ in either
GKBA ordering; $\Sigma^{COH}=\tfrac12\mathcal W[W_0-v](\mathbb 1)$ does not
depend on $\rho$; $V_H$ is linear. Eq. (1) is then exactly
$K\delta\rho=(K^H-K^W)\delta\rho$ of [TD-aGW interaction](td_agw.md), with no
linearization. Measured (§8): the literal Eq. (1) assembled in a rotated
instantaneous basis equals $-K^W\delta\rho$ to $1.4\times10^{-14}$ on the
synthetic bundle and $1.1\times10^{-11}$ on CrI3 516, and dropping the
coherences from $G^<$ misses it by 175% and 1220%; `screening = "frozen"`
through the propagator equals `isdf_model` bitwise on a pulse on both.

With a frozen *dynamical* $W$, the linearization of $\Sigma^c[G_\rho,W_0]$ in
$\delta\rho$ is $K$ plus a dynamical correction that vanishes as the pole
energies $\to\infty$ (static $W$). With $W$ updated, $\delta W\propto\delta f$
and the populations are $O(E^2)$, so linear response is exactly TD-aGW, the
full BSE of the kernel page, with either `dress`: `"none"` keeps $U=1$,
$f=\mathrm{diag}\rho$, and `"instantaneous"` dresses with
$K\delta\rho^{\rm car}=O(E^2)$ (§1.1), so $U-1$, $e-\varepsilon^G$ and $\delta W$
are $O(E^2)$. Measured (§8) for $\rho=V\rho^{\rm eq}V^\dagger$,
$V=e^{-i\epsilon A}$ with $A$ valence–conduction: the dynamic correction scales
as $\epsilon^{2.00}$ dressed, and is zero on the pure coherence $\epsilon X$,
$X=-i[A,\rho^{\rm eq}]$; the coherent twin, which shifts $e$ at $O(E)$ through
$K\delta\rho^{\rm coh}$, scales as $\epsilon^{1.02}$. On CrI3 516 ($A$ the
$x$-dipole valence–conduction block) the exponents are 2.000 and 1.002.

TDMODEL's outlook ([td_agw.md](td_agw.md), outlook) keeps $K\delta\rho^{\rm coh}$
and adds $\Sigma^{\rm dyn}[f]-\Sigma^{\rm dyn}[f^{\rm eq}]$ for the populations.
With `dress = "none"` the present scheme is that split plus one term: the
coherent part is $K\delta\rho$ exactly, the population part is
$\mathcal W[\delta W](-\rho^{\rm eq}_{\rm tot}-\delta\rho^{\rm car}+\tfrac12)$,
and $-\mathcal W[\delta W](\delta\rho^{\rm coh})$, the screened exchange of the
coherences with the changed $W$ (second order, $\delta f\,\delta\rho^{\rm coh}$),
is the term their split drops.

## 3. Conservation, and what is lost {#conservation}

### 3.1 Kept

* for the static and frozen members: $\mathrm{Tr}\,\rho_k$ per $k$, Hermiticity
  of $\Delta\Sigma$ (measured $\le1.2\times10^{-17}$), unitarity of the
  commutator flow (the spectrum of $\rho$ at $\Gamma=0$). The dynamical members
  keep the Hermiticity of $\rho$. The collision requires separate fresh-state
  trace and held-flow drift checks (§1.5); neither Pauli bounds nor exact
  trajectory particle conservation follows from the Hermitian split;
* $\Delta\Sigma[\rho^{\rm eq}]=0$ by reference subtraction. The raw collision
  must be tested for stationarity independently; a subtracted counterterm can
  impose it for the selected frozen coefficients;
* covariance under a rotation of the window basis: the populations are those
  of the instantaneous basis, not of the band gauge (the red twin that reads
  them in the fixed basis misses the reference by 5%);
* the coherent static member has linear response = TD-aGW = BSE (§2), dressed
  or not. The dynamical collision adds the full linearized kernel of Eq. (8).

### 3.2 Lost

* **Time locality.** $\Sigma(t,t')$ is replaced by a function of $\rho(t)$ alone;
  no memory, no non-Markovian dephasing.
* **Φ-derivability.** With $W$ updated, $\Delta\Sigma$ is not $\delta E/\delta\rho$
  of any functional of $\rho$ (the GW Φ functional is a functional of the
  two-time $G$, and Eq. (2) is not its stationarity condition), so the energy
  is not conserved exactly. The coherent frozen-W member is Φ-derivable from
  $\tfrac12\mathrm{Tr}\,\delta\rho K\delta\rho$ and conserves its energy.
  This statement does not extend to the Markov collision with frozen
  screening, finite broadening, projected active spaces and held rates.
* **Memory in the rates.** The collision term (§1.5) uses a frozen Hamiltonian
  and is held between refreshes; there is no non-Markovian dephasing. The
  corrected full-matrix electronic line does retain coherence-driven
  scattering, unlike the population approximation.
* **Coherence-driven screening** ($\delta W/\delta G$ at the drive frequency),
  by construction (§1.1).

## 4. Excited carriers and static screening {#carriers}

The same-side pairs of Eq. (5) carry $(f_a-f_b)/(E_a-E_b)$ for states at
different $k$ whose energies can be close (4.3 mRy in the synthetic test) and
whose populations are not a function of energy. Their static response is
large, and of either sign for an inverted population. Measured through the
propagator (§8): with the cross-gap terms only, the departure of the
`static_rpa` run from the frozen run scales as $E_0^{2.2}$ ($E_0$ = 2.5 and 5 $\times10^{-4}$ a.u.);
with the exact same-side pairs it grows 77× when $E_0$ doubles from 0.002 to
0.004 a.u. At fixed weak populations $\delta\chi_0$
is linear and $|W_0\delta\chi_0|\approx2\times10^{-3}$, so the growth is the
feedback of a large static carrier screening on the dynamics, not a
singular solve. On CrI3 516 (2v2c, after a 6 fs, $5\times10^8$ V/m pulse along
$x$, $\max|\delta\rho|=0.011$) the cross-gap part changes ΔΣ by
$1.8\times10^{-3}$ of $K\delta\rho$, and the exact same-side sum refuses:
920 same-side entries pair equal energies (within $10^{-6}$ Ry) with different
populations, where $(f_a-f_b)/(E_a-E_b)$ has no $\omega=0$ limit. Equal
energies come with the point group (partners at $k$ and $Rk$, which a
linearly polarized drive populates differently) and with the multiplets the
window closes. **Static ($\omega=0$) screening by non-thermal carriers is not
a usable production model**: the carrier response must be taken at the
frequencies it acts at (the GN-PPM or tangential member, with the
fractional contour route for $\chi_0^{ss}$), or the carriers thermalized
first. This is the case for the frequency-dependent push.

## 5. GW components reused, and their layout {#reuse}

| component | where | layout | per-step use |
|---|---|---|---|
| Laplace / imaginary-axis rules | `gw.minimax_screening.solve_laplace_minimax_interval` (:1060), `build_imag_probe_response_rule` (:1417) | host arrays | planned once on the union of the equilibrium and the expected instantaneous interval (`static_rule(margin=)`); held |
| Green tiles at a node | `gw.greens_function_kernel.build_G_tau` (:426) | $(k,\mu_X,s,\nu_Y,t)$ | $G_{\rm eq}$ of every band, every node, every refresh |
| $\chi_0$ products | `gw.w_isdf._get_chi_minimax_kernel_face` (:505), `_fused` (:772) | $(R,\mu_X,\nu_Y)$ | Eq. (5); needs weight rows (§9) |
| fractional $\chi_0$ | `gw.w_isdf.compute_chi0_contour_fractional` (:3349), `compute_chi0_direct_fractional` (:3657) | as above | $\chi_0^{ss}$ |
| Dyson | `gw.w_isdf.solve_w` (:2114), `meta=None` route | $(q,\mu_X,\nu_Y)$ | Eq. (6), unchanged (reused by the prototype) |
| GN-PPM fit | `gw.ppm_sigma.pole_fit_plan` (:956) + `fit_pole_model` (:993) = `fit_ppm` (:808), the driver's call; `minimax_screening.fit_gn_ppm_from_wc_pair` (:309) | $(q,\mu_X,\nu_Y)$ | `screening_update` (:1006): Eq. (6) at both supports, then the fit (§9 item 4) |
| tangential W | `gw.tangential_screening.screen_tangential_poles` (:443), `tangential_constructor.construct_tangential_poles` (:57) | bank and model stores on disk | §9 |
| Σ τ sweep | `gw.ppm_tau_kernel._sigma_subtile_kernel` (:283), `_get_sigma_kij_kernel` (:482); `ppm_pipeline.compute_ppm_sigma_pipeline` (:691); window entry `ppm_sigma.window_sigma_c` (:1611) | parent Greens $\times$ $W(\tau)$, window projection | GN-PPM / tangential Σ |
| static Σ | `gw.cohsex_sigma._make_cohsex_kernels_face` (:400); `bse.bse_stack_matvec.make_w_term` (:470) | $(b,n_X,m_Y,k)$ | Eq. (7) (prototype: `make_w_term` on the full band set) |
| static head | `gw.head_correction.static_head_terms_to_kij` (:1826), `fit_head_ppm` (:1508) | band diagonal | frozen in the prototype; §1.4 |
| frozen-W kernel | `tdagw.model.build_td_agw_apply` | $(b,k,n_X,m_Y)$ | $K\delta\rho$, unchanged |

## 6. Cached and recomputed {#cache}

| object | held for the run | rebuilt per refresh |
|---|---|---|
| $r_\mu$, $\tilde\zeta$, $V_q$, centroid $\psi$ of every band (`psi_full`, $2\cdot16N_kN_bn_sN_\mu/\sqrt P$ B/rank), $\varepsilon^G$, $f^{\rm eq}$ | ✓ | — |
| rules ($\tau_l,\alpha_l$), $e_{\rm sep}$ | ✓ (re-planned only when an instantaneous transition leaves the interval: `GATE dynsig_transition_outside_rule`) | — |
| $W_0(z_s)$ per support (folds $\chi_0^{ff}$), heads $W_h,v_h$ | ✓ | — |
| $G_{\rm frozen}(\tau)$, $G_{\rm eq}(\tau)$ | never stored | composed per node |
| $U,e,f$; $\delta G(\tau)$; $\delta\chi_0(z_s)$; $W(z_s,t)$; pole model; $\Delta\Sigma^{\rm dyn}$ | — | ✓ |

### 6.1 The t = 0 check {#t0}

$\chi_0^{ff}+\chi_0^{fa}(0)+\chi_0^{aa}(0)$, built from separate frozen and
active tiles at the run's own nodes, must give the run's $W_0$ by Dyson with
the run's $V$, and Eq. (7)'s $\Sigma^{SX}+\Sigma^{COH}$ at $\rho^{\rm eq}$
(plus the run's band-diagonal heads) must give the run's `sigma_diag.dat` in
the window. The cross term is not small: $\chi_0^{fa}$ is 47% of
$\max|\chi_0|$ on the synthetic bundle, and dropping it, or counting the
active valence as empty, fails the check by orders of magnitude (§8).

On CrI3 516 (`05_gw_cohsex_bundle`: 6×6 k, 160 bands, $N_\mu$ 978, window
0-based [128, 132), the run's interval [0.110, 6.130] Ry re-solved to 11 nodes,
max error $2.9\times10^{-8}$): $W(0)$ from the split reproduces the run's
`W0_qmunu` to $1.3\times10^{-9}$ (relative, max over all 36 q, q = 0
included); $\chi_0^{fa}$ is 33% and $\chi_0^{aa}$ 6.1% of $\max|\chi_0|$.
Σ^SX + Σ^COH of the window reproduces `sigma_diag.dat` (sigSX, sigCOH; eV, six
decimals; $|\Sigma^{SX}|\le12.9$ eV) to $7.5\times10^{-6}$ eV over 4 bands ×
36 k, and to $7.6\times10^{-6}$ eV from the run's own $W_0$, so the residual is
not $\chi_0$'s; it is consistent with the Ry→eV constant (the check converted with
13.605693122994, the writer with `common.units.RYD_TO_EV` = 13.6056980659,
$3.6\times10^{-7}$ relative = $4.7\times10^{-6}$ eV at 12.9 eV) plus the
file's rounding. Tolerance $10^{-5}$ eV. The twins: $\chi_0^{fa}$ dropped
0.41 eV, the active valence counted empty 0.10 eV, the heads dropped 0.72 eV.

**GN-PPM** (`07_gw_gnppm_bundle`: the 05 deck with `compute_mode = gn_ppm`). A
GN-PPM run persists $W(0)$ but neither $W(i\omega_p)$ nor its pole model, so
the check (`tests/tdagw/_dynsig_gnppm_516_case.py`) replays the GW driver in
the same process on the 07 deck and reads both supports, the fit plan and the
poles at the fit seam. The replay (branch) matches the 07 arm (run on the
base tree) bitwise: all 15 `sigma_mnk.h5` datasets and `sigma_diag.dat`.
$\chi_0^{ff}+\chi_0^{fa}+\chi_0^{aa}$ at both supports (10 static and 24
probe nodes on [0.110, 6.130] Ry, $\omega_p=2$ Ry, probe max error
$8.7\times10^{-9}$) through `screening_update` gives the run's $W(0)$ to
$1.3\times10^{-14}$ and $W(i\omega_p)$ to $3.4\times10^{-15}$ (relative, max over
36 q; q = 0: $9.6\times10^{-15}$, $1.3\times10^{-15}$), and `W0_qmunu` to
$1.1\times10^{-14}$. The poles match the run's fit with identical valid masks
(1,984,518 of 34,574,400 modes invalid, 5.7%): $B$ to $3.5\times10^{-12}$,
$D$ to $5.3\times10^{-11}$, $\Omega$ to $3.0\times10^{-8}$ (relative to the largest live
value); on the live modes $\max|D|/\max|B|=2.0\times10^{-3}$. $\chi_0^{fa}$ is 33% (static)
and 17% (probe) of $\max|\chi_0|$. `window_sigma_c` on these poles and
`exchange_sigma` (heads $W_h$, $v_h$) give the window block of `sigma_mnk.h5`
(both on-shell tables, off-diagonals included, float64,
`common.units.RYD_TO_EV`): $\Sigma^c$ to $2.5\times10^{-14}$ eV ($|\Sigma^c|\le5.03$ eV),
$\Sigma^x$ to $1.7\times10^{-13}$ eV ($|\Sigma^x|\le24.9$ eV), their sum to
$\le1.9\times10^{-13}$ eV (the file's `sigma_total_kij_ev` is $\Sigma^x+\Sigma^c+V_H$
exactly). The diagonal matches `sigma_diag.dat` to $9.5\times10^{-7}$ eV (six
printed decimals). On the run's own poles the sweep gives $1.8\times10^{-15}$ eV.
The COHSEX check's $4.7\times10^{-6}$ eV floor is absent: this check uses the
writer's constant and reads float64. The twins: $\chi_0^{fa}$ dropped
0.34 eV ($W(0)$ off by $1.6\times10^{-2}$), the pole order swapped ($D\to-D$)
8.2 meV, the frozen bands omitted from $G$ 3.59 eV.

## 7. Cost per refresh {#cost}

One refresh = $\delta\chi_0$ at every support (one $G_{\rm eq}$ composition
per node, the GW $\chi_0$ build), the Dyson solves on the **full** $q$ set (a
general drive breaks the point group; the GW runs below use the IBZ wedge),
the pole model, and the window Σ. From the GW stage walls of the 471 and 516
runs (`gwjax.out` MAJOR-STAGE TIMING; 4 × A100-SXM4-80GB, one rank per GPU,
`linalg = local`, the runs' allocator), with Dyson scaled from the wedge to
the full zone:

| system (bands in the sums) | $N_k$, $N_\mu$ | $\chi_0$ static + probe | Dyson, full $q$ | window Σ | refresh | frozen `apply` |
|---|---|---|---|---|---|---|
| 516 6×6, 2v2c (160), GN-PPM (`07` replay, warm) | 36, 978 | 0.92 s (the run's χ0 stage, both supports) | 0.15 s (`screening_update`: both solves + fit) | 3.1 s (`window_sigma_c`) | **~4.2 s** | 2.95 ms |
| 516 6×6, 2v2c (160), tangential (`04`), full refit (measured, below) | 36, 978 | bank 10.0 s + moments 0.7 s | in the bank | 5.1 s + rebase 4.1 s | **34.3 s** (constructor 13.8 s) | 2.95 ms |
| 471 8×8 (898), N_μ 3000 (`14_bseprod_c3000`) | 64, 3000 | 1.1 + 2.4 s | 2 × 0.2 × 6.4 = 2.6 s | 16.6 + 11.7 s | **~34 s** | — |
| 471 8×8 (898), N_μ 6000 (`15_bseprod_c6000`) | 64, 6000 | 3.7 + 8.7 s | 2 × 0.9 × 6.4 = 11.5 s | 86.4 + 12.4 s | **~123 s** | — |
| 30×30, 42v × 14c (`34_bseprodb_df3000r8_w88_144`) | via the 8×8 parent | as 8×8 | as 8×8 | window on 30×30 | **8×8 + densify** | 95.4 ms |
| 518 12×12 (898), 30v × 30c (`32_bseprodb_k12_c3000`) | 144, 3000 | 2.4 + 14.6 s | 2 × 0.3 × 7.6 = 4.5 s | 46.3 + 13.9 s | **≤ 82 s** | 309.3 ms |

Measured, the static member (`screening="static_rpa"`: Eq. (5) cross-gap,
Dyson on 36 q, Eq. (7) on the window, 160 bands) costs 0.41 s per warm call on
516 at 4 A100, 139× the frozen `apply`; the exact same-side enumeration adds
0.54 s. The GN-PPM row is measured (4 × A100, warm compile cache): the
07 replay's χ0 stage, and the 516 case's `screening_update` and
`window_sigma_c` walls (first call 7.2 s); the TD split
(`dynsig.chi0_split`) itself was not timed. "Window Σ" is the Σ τ sweep plus the other Σ stages except exchange and
Hartree, which $K\delta\rho$ already carries, measured on the runs' own
160-band Σ window (`nval 130`, `ncond 30`): for a 30v × 30c window it is an
upper bound. The Dyson column scales the runs' wedge solves (10 q at 8×8, 19
at 12×12) to the full zone. The frozen
`apply` walls are TDPROP's (516 2v2c) and TDMODEL's (30×30, 12×12) at b = 1;
at 30v × 14c on 6×6 k it is 9.0 ms.

**Earlier arithmetic-operator baseline, the collision term on origin/main** (516 6×6, 160
bands, $N_\mu$ 978, 4 × A100, warm; τ = distinct Σ τ nodes of the sweep):

| refresh (2v2c window [128, 132)) | τ | wall per refresh |
|---|---|---|
| frozen W, full sweep on the GW run's on-shell list (incumbent) | 206 (275 once both branches are live) | 3.26–3.29 s (4.23 s) |
| frozen W, split: active part (frozen part 48 τ, 1.09 s, once at t0) | 44 (88) | 0.95–1.00 s (1.56 s) |
| refreshed W, split: δχ0 at 0 and $i\omega_p$ | — | 1.85 s |
| refreshed W: both Dyson solves + the run's pole fit | — | 0.40 s |
| refreshed W: frozen part on W(t), window plan (GW list: 207 τ, 3.26 s) | 48 | 1.10 s |
| refreshed W: active part on W(t) | 44–111 | 0.98–2.06 s |
| refreshed W, total | | 4.3–5.4 s |

On the 10v14c window [120, 144): incumbent 206 τ, 3.34 s; split active 68 τ,
1.29 s (182 τ, 2.82 s hot; frozen part 76 τ, 1.49 s); refreshed δχ0 5.16 s and
Dyson + fit 1.58 s. The frozen part's τ count is set by the window's own
energies (48 or 76 τ against 181–207 τ on the GW list); the active part's by its
live branches. δχ0 on the window is the bubble's change only ($\chi_0^{ff}$ is in
$W_0$): its same-side sum grows with $n_A$ (2v2c 1.85 s, 10v14c 5.16 s).

**Earlier arithmetic-operator baseline, the tangential collision term** (branch
`feat/td-agw-dynsig-spm-2026-10-18`; 516 6×6, 160 bands, $N_\mu$ 978, K = 1761
poles at every q, 4 × A100, warm; medians over the refreshes of the driven runs):

| refresh (2v2c window [128, 132)) | wall per refresh |
|---|---|
| refit, V1 (5×10⁸ V/m, 0.25 fs, 31 refreshes) | **34.3 s** |
|   bank: direct 2.1, Dyson 3.4, lines 2.1, rule nodes and host 2.4 | 10.0 s |
|   moments | 0.7 s |
|   constructor: Gram 8.0, directions 2.0, writer 2.9, other 0.9 | 13.8 s |
|   window Σ: frozen part 2.1 (52 τ), active part 3.0, census 0.4 | 5.5 s |
|   rebase: $C[\rho^{\rm eq}]$ on $W(t)$ | 4.1 s |
| refit, V1, 3×10⁹ V/m (hot sweeps, 130 τ) | 35.6 s |
| refit, V2′ ($\rho^{\rm eq}$; bank 18.7 s with 156 rule nodes, constructor 18.6 s) | 46.9 s |
| frozen tangential W, sweep only | 2.9 s |

The refit is 72% of a refresh. Against the GN-PPM refresh (4.3–5.4 s) it is
7×, against the frozen-W split (1.46 s) 23×. The constructor wall varies
between runs (13.7–18.1 s median; the Gram reduction 8–12 s). At a 0.25 fs
cadence an 8 fs drive spends 31 × 34 s ≈ 18 min in refreshes on 4 A100.

The 30×30 W update runs on the 8×8 parent (the 30×30 NSCF has 200 bands, not
the 898 of the sums) and is densified as W already is
(`bse_densify`, srlr/c1); the window populations are folded to the parent grid
through the htransform. **Every-call refresh is unaffordable**: at 80 ΔΣ calls
per fs (cfm4, 50 as, two corrections) the 12×12 refresh is up to 1.8 h per fs
on 4 A100, up to 265× the frozen `apply`. Memory: with no point-group symmetry the
$G_{\rm eq}$ parent tiles at 12×12 are $144\,(2\cdot3000)^2\cdot16$ B = 83 GB
each (20.7 GB/rank at P4), so the refresh needs P16, k-chunked Greens
(`feat/bse-wterm-chunking`) or a C3-symmetric drive (σ± at normal incidence on
M ∥ z keeps C3: one third).

### 7.1 Refresh policy {#refresh}

The column-sampled collision refreshes its electronic lines and, for `joint`,
both screening bubbles inside the converged material snapshot. `joint_frozen`
holds the same reduced equilibrium screening. A fixed positive refresh
interval tracks pure coherences, which may evolve with unchanged band
populations. Fresh-state number residual and trace drift during the preceding
held interval are reported separately. `collision_screening = refreshed` and
`tangential` are refused at entry by
`GATE dynsig_collision_keldysh_screening` (§1.4). The $W$-refresh policies,
costs and trajectories described below are prior arithmetic-operator
baselines from retained development machinery, not currently runnable
collision configurations.

$\delta W$ follows the populations, which follow the pulse envelope and the
carrier relaxation, not the optical period. The production design refreshes
Eq. (6) and the pole model when $\max_k|\delta f|$ has moved by a set
tolerance since the last refresh, and in between applies
$\Delta\Sigma=K\delta\rho+\Delta\Sigma^{\rm dyn}_{\rm last}$ (its coherent part
exact, its population part held). The refresh is a host-side decision at a
chunk boundary, so the jitted step stays one program. The collision term
(§1.5) refreshes this way now: `[lorrax] collision_refresh_fs` (cadence) and
`collision_refresh_df` (population tolerance), one line per refresh in the log's
`Collision refreshes` section. At one refresh per fs,
a 30 fs 12×12 drive costs at most 30 × 82 s + 2400 × 0.31 s ≈ 53 min on 4 A100.
A refresh can happen only at a chunk end, and `chunk` counts samples: at
`chunk = 5` and `dt_measure = 50` as a chunk is 0.25 fs, the shortest cadence (a
0.125 fs cadence then refreshes every chunk, as 0.25 fs does); 0.125 fs needs
25 as samples.

**Prior refreshed-screening baseline** (`collision_screening = refreshed`,
currently refused; §1.5). The retained machinery refreshes
Eq. (6) and the pole model with the rates. Its refresh line adds the walls (δχ0
at both supports, Dyson + fit, frozen and active sweeps), the invalid-mode count
and its flips (since the last refresh and against $\rho^{\rm eq}$), the largest
$|\Delta\Omega|$ over the modes valid in both, $\max|\delta W|/|W_0|$ at both
supports and the degenerate pairs taken at their principal value.
The subtracted form keeps $C[\rho^{\rm eq}]$ at the t0 rates (W0); with $W(t)$
the regularization tails of $C[\rho^{\rm eq}]$ (28 meV on the diagonal at
516) change with $W$ and are no longer cancelled. `window_collision(rebase=True)`
takes $C[\rho^{\rm eq}]$ at the rates of $\rho^{\rm eq}$ on $W(t)$ (one more split
sweep at $f^{\rm eq}$, 2.1 s on 516 2v2c); on the 516 drives it removes the
population model's measured tail-induced carriers (§1.5). Rebasing is an
optional counterterm approximation, not a formal default for a future
nonequilibrium lesser interaction.

**Prior tangential screening baseline** (`collision_screening = tangential`,
currently refused; §1.4). The retained machinery refits
the whole W stage at each refresh and used rebased $C[\rho^{\rm eq}]$ on
$W(t)$ by default (`collision_rebase = auto`). `on` with the admitted frozen
screening remains refused. Its source is the GW driver on `collision_source`
(the SPM deck; it may differ from `bundle_input` only for tangential). On 516
the refreshed run is one program per run (no recompiles over 15–63 refreshes);
at $\rho^{\rm eq}$ the collision stays zero through the refreshes (max
deviation $5\times10^{-14}$, held flow $3\times10^{-11}$ meV). Cadence
($\max_t|\Delta n_c|/\max n_c$, 8 fs drives, against 0.125 fs with 25 as
samples): 0.25 fs is within 0.9% at 5×10⁸ and 3×10⁹ V/m, 0.5 fs within 2.4% and
0.9%; P(t) within 0.35%. The refreshed W moves P(t) by 4.6% against the frozen
tangential W at 3×10⁹ V/m, 0.07% at 5×10⁸ V/m; the held $\Delta\Sigma^{\rm h}$
jumps by at most 13.8 meV at a refresh (3×10⁹ V/m; GN-PPM refreshed screening:
77 meV), the pole count stays K = 1761 and no gate refuses (V1).

## 8. Validation {#validation}

The column-sampled MGKBA collision requires an independent dense positive-time
or direct-resolvent reference with noncommuting $H_s$ and $\rho$, establishing:
slot conversion ($R_p=\mathrm{cond}[1]$, $R_h=\mathrm{val}[0]^\dagger$), $D$
and $\Gamma$, equivalence of Eq. (8) to the raw in/out expression, Hermiticity,
diagonal reduction, degenerate-block unitary covariance, and matching full-$\rho$
/ $W_0$ static-limit double-counting checks (with wrong hole slots and
arithmetic averaging failing as negative controls). On reciprocal poles with
matching active spaces, the fresh-state weighted trace residual must match dense
cancellation to quadrature tolerance; density eigenvalue bounds, raw equilibrium
residual vs $\eta$, trajectory trace drift vs refresh cadence, and §1.5's
[response/noise gates](#keldysh-screening) are tracked separately.

Automated gates covering these components:
- **`tests/gates/gate_tdagw_dynsig.py`** (CPU 2×2 & 4×A100, independent NumPy
  reference): verifies frozen/active $\chi_0^{ff}+\chi_0^{fa}+\chi_0^{aa}$
  ($1.4\times 10^{-12}$), $\delta\chi_0$ ($4.7\times 10^{-13}$), total $\Delta\Sigma$
  ($1.5\times 10^{-13}$), dressed fixed point ($4\times 10^{-14}$ driven /
  $1.9\times 10^{-9}$ hot), literal static limit ($1.4\times 10^{-14}$), and
  exact frozen equivalence to `isdf_model` (each paired with red-twin controls).
- **`tests/gates/gate_tdagw_collision_instbasis.py` & `gate_tdagw_dynsig_sigma.py`**:
  verify vertex branch tables ($9.5\times 10^{-9}$), hole-slot sign (G7/R5),
  degenerate unitary covariance ($1.6\times 10^{-15}$), Hermitian $\Gamma, D$,
  fixed-point convergence ($4.1\times 10^{-14}$), and exact $t_0$ reproduction
  at $\rho^{\rm eq}$.
- **`tests/tdagw/test_spm_refresh_cpu.py`, `_dynsig_516_case.py`, `_spm_refresh_516_case.py`**:
  verify CrI₃ 516 4×A100 loader/stored-$W_0$ parity ($\le 7\times 10^{-16}$),
  frozen propagation bit-identity, dressed $E^3$ pulse scaling, tangential
  equilibrium refit bit-identity, and zero perturbation to equilibrium GW outputs.
