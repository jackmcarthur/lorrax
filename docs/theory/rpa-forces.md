# Forces from one backward pass {#rpa-forces}

`rpa_forces = true` writes what the RPA energy at the PBE orbitals adds to the forces of the DFT run: exact
exchange in place of $E_{xc}$, and the RPA correlation energy. `gw_density_file` writes the force of excited
electrons and holes, minus the gradient of their GW energies. Each is the gradient of one number, so one
backward pass gives all atoms and directions together. This page derives the pass. What only electrons and
holes need is in [Forces of excited electrons and holes](exciton-forces.md).

Code: `gw.forces`. The text names the functions, the [codebase map](../codebase.md#srcgw) the modules. From deck to
file: [how-to](../how-to/forces.md). Deck keys: [input reference](../input_reference.md#forces).

The *stored* bands are the lowest $N_b$ (`number_bands_chi`). The [band tail](band-tail.md) supplies the *omitted*
bands above them from moments. Energies are in Ry and count from the top of the valence bands.

| symbol | meaning |
|---|---|
| $i$; $a$; $n$, $m$ | occupied state; internal state of a sum; outer states: the occupied ones or the carriers. A letter stands for a band and a k point |
| $\varepsilon_n$, $E_{\rm gap}$, $\Delta$ | DFT energy; DFT gap; lowest transition energy into an omitted band |
| $p_n$ | weight of a carrier: positive for an electron, negative for a hole |
| $N_k$, $g_s$ | number of k points, and of q; electrons per orbital: 2, for [spinors](#spinors) 1 |
| $v$, $W$ | bare and screened Coulomb interaction |
| $F_\mu$ | Coulomb-orthonormal potential of interpolation vector $\mu$ at momentum q |
| $K_q$; $S_q$ | response between the $F$'s, positive; $1-(1+K_q)^{-1}$, that is $v-W$ between the $F$'s |
| $H$, $V_{\rm NL}$ | Kohn–Sham Hamiltonian; its nonlocal part, projectors in spheres around the atoms |

## 1 The two energies {#energies}

$$
E_{\rm RPA}=E_{\rm DFT}-E_{xc}+E_x+E_c,\qquad
E_c=\frac1{N_k}\sum_q\int_0^\infty\!\frac{d\nu}{2\pi}\,\bigl\{\ln\det[1+K_q(i\nu)]-{\rm Tr}\,K_q(i\nu)\bigr\},
\tag{RF 1}
$$

$$
K_q(i\nu)=\frac{2g_s}{N_k}\sum_{i,a}\frac{x}{x^2+\nu^2}\,b_{ai}^\dagger b_{ai},\qquad
x=\varepsilon_a-\varepsilon_i,\qquad b_{ai,\mu}=\langle a\vert F_\mu\vert i\rangle ,
\tag{RF 2}
$$

with $E_{\rm DFT}$ the total energy of the DFT run, $E_{xc}$ the xc energy of its valence electrons ([with a core charge](#slope) not all of the xc energy
that `pw.x` prints), $E_x$ the exact exchange of its occupied
orbitals, and $i\nu$ an imaginary frequency. The second energy belongs to the carriers,

$$
J=\sum_np_n\,E^{GW}_n,\qquad
E^{GW}_n=\varepsilon_n+\langle n\vert\Sigma_x+\Sigma_c(\varepsilon_n)-V_{xc}\vert n\rangle ,
\tag{RF 3}
$$

with $V_{xc}$ the PBE potential and $\Sigma_x$, $\Sigma_c$ the exchange and correlation parts of the self-energy.

At every geometry the orbitals and energies are those of its own DFT ground state. So both energies are
functions of the atomic positions alone, and the derivative has to follow the states. The $F_\mu$ are kept fixed.
This is an approximation, because the interpolation vectors are fitted anew at every geometry; its error is contained in the [accuracy tables](#accuracy).

## 2 The slope of an energy {#slope}

The backward pass collects what multiplies each change, the cotangents. Both energies end in the same list
(`meanfield.Slope`):

$$
dE=\sum_n2\,{\rm Re}\,\langle n\vert dH\vert\chi_n\rangle+\sum_i2\,{\rm Re}\,\langle di\vert R_i\rangle
+\sum_r\bigl[\bar V\,dV_{\rm KS}+\bar V_{xc}\,dV_{xc}+\bar\rho\,d\rho_{\rm core}\bigr]+\sum_A\Pi_A\cdot dR_A .
\tag{RF 4}
$$

$r$ runs over the FFT grid and $A$ over the atoms with projectors. $dH$ and $dV_{\rm KS}$ are the changes of the
whole Kohn–Sham Hamiltonian and of its local potential. They contain the Hartree and xc response to the
change $\vert di\rangle$ of the occupied orbitals. $\rho_{\rm core}$ is the core charge of the pseudopotentials.

| part | field | comes from |
|---|---|---|
| $\vert\chi_n\rangle$ | `pairs` | states that mix among themselves, and the carriers ([7](#following)) |
| $\vert R_i\rangle$ | `rhs` | occupied orbitals that mix with empty ones ([7](#following)); $E_x-E_{xc}$ |
| $\bar V(r)$ | `local` | the potential inside the closure ([6](#closure)) |
| $\bar V_{xc}(r)$ | `xc` | $-V_{xc}$ in (RF 3): minus the density of the carriers |
| $\bar\rho(r)$ | `core` | the core charge inside $-E_{xc}$ |
| $\Pi_A$ | `projector` | the projectors inside the closure ([6](#closure)) |

JAX differentiates LorraX's own forward functions: the closure of one orbital, the powers of the projectors,
the Hartree and xc potential, the ionic potential. Only the sums over stored bands and the matrix functions
have adjoints written by hand.

$E_x-E_{xc}$ needs no pass through $K$. It changes with the occupied orbitals and the core charge only:
$\vert R_i\rangle=(g_s/N_k)\,(\Sigma_x-V_{xc})\,\vert i\rangle$ and $\bar\rho(r)=-V_{xc}(r)\,\delta\Omega$,
with $\delta\Omega$ the volume of one grid point.

With `nlcc = true`, the default, the energies keep $E_{xc}[\rho_{\rm val}+\rho_{\rm core}]-E_{xc}[\rho_{\rm val}]$ of DFT, and
exact exchange and correlation replace $E_{xc}[\rho_{\rm val}]$ only. The $V_{xc}$ taken out in $\vert R_i\rangle$
and in (RF 3) is then that of $\rho_{\rm val}$, and so is $K_{xc}[\bar V_{xc}]$ in (RF 18). It does not see the
core charge: $\bar\rho=0$, and $\bar V_{xc}$ drops out of the factor of $d\rho_{\rm core}$ in (RF 19).

The energy that belongs to the forces is therefore $E_{\rm DFT}-E_{xc}[\rho_{\rm val}]+E_x+E_c$. The head of `rpa_forces.dat` holds $E_{xc}[\rho_{\rm val}]$ and what
has to be added to the energy of the DFT run. The "xc contribution" in the output of `pw.x` is $E_{xc}[\rho_{\rm val}+\rho_{\rm core}]$. In a CO molecule its slope along the
bond differs by 1.2 eV/Å at 1.21 Å and by 2.0 eV/Å at 1.13 Å, where that of $E_x-E_{xc}[\rho_{\rm val}]$ is 4.6 and 4.2 eV/Å.

## 3 Frequencies and times {#quadrature}

**Frequencies.** Two transitions $x_1$, $x_2$ ask for

$$
\int_0^\infty\!\frac{d\nu}{2\pi}\,\frac{4x_1x_2}{(x_1^2+\nu^2)(x_2^2+\nu^2)}=\frac1{x_1+x_2}.
\tag{RF 5}
$$

The integrand is a difference of two terms $\propto1/(x^2+\nu^2)$, so a sum over frequencies is right for every pair if
$\sum_jw_j\,4x/(x^2+\nu_j^2)=1$ for every single $x$, from the gap to 60 Ry. That is $x$ times a rational function of $x^2$ that
approximates the sign function, and the best one is known in closed form (Zolotarev): the $\nu_j$ are
$E_{\rm gap}\,{\rm sn}/{\rm cn}$ at the odd multiples of $K/2N_\nu$, for elliptic functions of modulus
$\sqrt{1-(E_{\rm gap}/60\ {\rm Ry})^2}$, and the $w_j$ follow from the points between them (`quadrature.frequency_rule`). Each
point more divides the error by $\exp[\pi^2/\ln(240\ {\rm Ry}/E_{\rm gap})]$, about 3.5 at a gap of 1.2 eV. The error is spread
evenly over all transitions, and the slope of $E_c$ in an energy has about ten times as much of it as the value. So the code takes the
smallest even number $N_\nu$ from 8 to 64 with an error in (RF 5) below $10^{-4}$: 14 at a gap of 1.2 eV, 16 at 0.3 eV.
Carriers start the frequencies lower than the gap ([excitons](exciton-forces.md#rule)). `force_frequencies` sets $N_\nu$ by hand. The run
warns when the error exceeds 1 % and refuses non-positive gaps or spans (`GATE forces_quadrature`).

**Times.** For $x$ from the gap to the width of the stored bands (`quadrature.ResponseRule`),

$$
\frac{x}{x^2+\nu^2}\simeq\sum_lc_{\nu l}\,e^{-x\tau_l}+c'_\nu\,x+c''_\nu\,x^3 .
\tag{RF 6}
$$

$e^{-x\tau}$ is a function of $\varepsilon_a$ times one of $\varepsilon_i$, so the two sums separate. Backwards the orbitals see
difference quotients in the energies ([5](#stored)), so the sum has to have the slope in $x$ as well. The $\tau_l$ are those
with the smallest squared error of value and slope, both relative to the value at the same $x$, for all $\nu_j$ together; LorraX's
minimax times for $1/x$ are where the search starts. Their number grows until the slope is right to 0.1 % everywhere. For a gap of 1.2 eV and
stored bands up to 60 eV above it that takes 10 times. Ten minimax times with weights fitted to the values alone are right to 0.2 % in
the value, and 15 % off in the slope. The powers cost nothing, because the moments of the stored bands are needed anyway ([6](#closure)). Those moments
count the occupied states among the $a$. In odd powers the pairs of two occupied states cancel. The internal line of
$\Sigma_c$ has [a rule of its own](exciton-forces.md#rule).

## 4 The matrices of one q {#matrices}

With $w_\nu$ the weight of a frequency, $1/2\pi$ included,

$$
dE_c=\frac1{N_k}\sum_{q,\nu}{\rm Tr}[\bar K_\nu\,dK],\qquad \bar K_\nu=-w_\nu S,\qquad
S=1-(1+K)^{-1}=(1+K)^{-1}K .
\tag{RF 7}
$$

For the carriers let $S_s$ be a few samples of $S$, and $L_s$ the internal Green's function contracted with the
weights $p_n$, the part that stands with sample $s$. Then the $\Sigma_c$ part of $J$ and its change are

$$
J_c=\frac1{N_k}\sum_{q,s}{\rm Tr}[S_sL_s],\qquad
dJ_c=\frac1{N_k}\sum_{q,s}\bigl({\rm Tr}[\bar K_s\,dK_s]+{\rm Tr}[S_s\,dL_s]\bigr),\qquad
\bar K_s=(1+K_s)^{-1}L_s\,(1+K_s)^{-1} .
\tag{RF 8}
$$

The first term is (RF 7) with another $\bar K$. The second is a sum of the same kind, with the carriers in place
of the occupied states. So the same functions run both energies backwards.

### The tail functional {#functional}

The omitted bands form a positive measure $d\mu(x)$ over transition energies $x\ge\Delta$. Only its moments
$m_\kappa=\int x^\kappa d\mu$ are known, $\kappa=0\ldots3$. In units of $\Delta$ the tail of the response is

$$
K^{\rm tail}=\frac{2g_s}{\Delta}\,\mathcal F,\qquad
\mathcal F=\int\!d\mu\,\frac{x}{x^2+\nu^2}=\int\!\frac{d\mu}{B(x)},\qquad B(x)=x+\frac{\nu^2}{x} .
\tag{RF 9}
$$

In the space of the functions $1$ and $x$ this resolvent has a stationary functional. Its trial function
$t_0+x\,t_1$ is made of two matrices. With ${\rm He}[A]=\tfrac12(A+A^\dagger)$ (`solvers.moment_tail.functional`),

$$
\mathcal F[m;t]={\rm He}\bigl[t^\dagger(2g-Bt)\bigr],\quad
t=\begin{pmatrix}t_0\\t_1\end{pmatrix},\quad g=\begin{pmatrix}m_0\\m_1\end{pmatrix},\quad
B=\begin{pmatrix}m_1+\nu^2m_{-1}&m_2+\nu^2m_0\\m_2+\nu^2m_0&m_3+\nu^2m_1\end{pmatrix} .
\tag{RF 10}
$$

$m_{-1}=\int d\mu/x$ is the same functional at $\nu=0$, where $B$ does not contain it. The $t$ solve
$\hat K t=\tilde g$ with trial moments $\tilde m_\kappa$ that the band tail has made [safe to invert](band-tail.md#moments):
it adds a small regular part $c^{\rm reg}_\kappa\bigl(w R_0+{\rm iso}\,{\rm top}(R_0)\,I\bigr)$ made from the stored
zeroth moment $R_0$, and it repairs what no positive measure can have (`consistent_third`, `confine_zeroth`). $\mathcal F$
itself evaluates the moments $m$ without the regular part.

At fixed $t$, $\mathcal F$ is linear in the moments, and the direct cotangent map $C\mapsto\{P_\kappa\}$
is exact linear in the Hermitian matrix $C$ (`solvers.moment_tail.pull`),

$$
{\rm Tr}[C\,d\mathcal F]\Big\vert_t=\sum_{\kappa=-1}^3{\rm Tr}[P_\kappa\,dm_\kappa],\qquad
\begin{aligned}
P_0&=2\,{\rm He}[t_0C]-2\nu^2\,{\rm He}[t_1C t_0^\dagger],&P_2&=-2\,{\rm He}[t_1C t_0^\dagger],\\
P_1&=2\,{\rm He}[t_1C]-t_0C t_0^\dagger-\nu^2\,t_1C t_1^\dagger,&P_3&=-t_1C t_1^\dagger,\\
P_{-1}&=-\nu^2\,t_0C t_0^\dagger .
\end{aligned}
\tag{RF 11}
$$

Because $t$ solves $\hat K t=\tilde g$ on the regularized trial moments $\tilde m$ rather than $Bt=g$ on $m$, the residual
$r=g(m)-B(m,m_{-1};\nu^2)\,t$ is of first order in the regularizer weight $w$ (and also nonzero for carriers, which share
one $t$ with the occupied states). The exact trial-vector derivative $dt=\hat K^{-1}(d\tilde g-d\tilde K\,t)$ therefore
contributes the following, which is [small](#accuracy) and off by default (`gw.forces.matrices.FOLLOW_TRIAL`); without it the slope keeps $t$ and the regular part fixed:

$$
{\rm Tr}[C\,d\mathcal F]\Big\vert_m=2\,{\rm Re}\,{\rm Tr}[\bar t^\dagger dt]
=\sum_{\kappa=-1}^3{\rm Tr}[\tilde P_\kappa\,d\tilde m_\kappa],\qquad
\bar t=r\,C,\qquad \hat K\,\bar g=\bar t,
\tag{RF 11a}
$$

where `solvers.moment_tail.schur_cholesky_solve` reuses the three Cholesky–Schur factors $(L_{22},U_{12},L_S)$ already
formed for $t$ (zero extra factorizations) and `solvers.moment_tail.pull_trial` maps $(\bar g,t)$ onto
$\{\tilde P_\kappa\}$ via $A_{00}=2\,{\rm He}[\bar g_0 t_0^\dagger]$,
$A_{01}=2\,{\rm He}[\bar g_0 t_1^\dagger+\bar g_1 t_0^\dagger]$, $A_{11}=2\,{\rm He}[\bar g_1 t_1^\dagger]$:

$$
\tilde P_0=2\,{\rm He}[\bar g_0]-\nu^2 A_{01},\quad
\tilde P_1=2\,{\rm He}[\bar g_1]-A_{00}-\nu^2 A_{11},\quad
\tilde P_2=-A_{01},\quad \tilde P_3=-A_{11},\quad \tilde P_{-1}=-\nu^2 A_{00} .
\tag{RF 11b}
$$

At $\nu=0$ (`closing_stage`), $P_{-1}$ pulls back directly onto $m_{0\ldots 3}$ via (RF 11) and also drives one static
adjoint solve $\hat K_0\,\bar g^{(0)}=r^{(0)}P_{-1}$ (combining occupied and carrier residuals when carriers are active),
while $\tilde P_{-1}$ pulls back directly onto $\tilde m_{0\ldots 3}$ since $\tilde m_{-1}=\tilde g^\dagger\hat K_0^{-1}\tilde g$
is stationary in $t^{(0)}$. Holding only the rare nonlinear moment repairs (`consistent_third`, `confine_zeroth`, which are
inactive on well-conditioned positive measures) fixed, the chain rule through `omitted_moments` folds $\tilde P_{0\ldots 3}$
into the occupied moments (and carrier moments with weight `share`) and propagates
$\bar R=\sum_{\kappa=0}^3 c^{\rm reg}_\kappa\tilde P_\kappa$ exactly through $d\bigl(w R_0+{\rm iso}\,{\rm top}(R_0)\,I\bigr)$
into the stored zeroth-power channel $Z_{n_\tau+0}$ (and $Z^{\rm line}_{n_{\rm line}+1}$ when `share > 0`).
In $K$, $C=(2g_s/\Delta)\,\bar K$, at $q=0$ with the $\bar K$ of rank three from the [cell around Γ](#head). Summed over the frequencies, each q keeps four matrices $s_\kappa$
per set of outer states. They multiply the changes of the moments $M_\kappa$, in Ry, a closure over all bands minus the
stored ones:

$$
\sum_{q,\kappa}{\rm Tr}[s_\kappa\,dM_\kappa],\qquad M_\kappa=M_\kappa^{\rm all}-M_\kappa^{\rm stored} .
\tag{RF 12}
$$

### The cell around Γ {#head}

The Coulomb matrices leave out $q+G=0$. There a pair of an empty state $a$ and an occupied one $i$ has the element
$q\cdot v_{ai}/x$, with $v=\partial H/\partial k$ LorraX's velocity. With $v(q)$ the Coulomb interaction and $\Omega$ the volume of the cell,

$$
\epsilon(q,i\nu)=1+v(q)\;q\cdot A\cdot q,\qquad
A_{\alpha\beta}=\frac{2g_s}{N_k\Omega}\sum_{ai}\frac{v^{\alpha*}_{ai}v^\beta_{ai}}{x\,(x^2+\nu^2)}-w_\alpha^\dagger(1+K)^{-1}w_\beta,
\tag{RF 20}
$$

$w_\alpha$ being the same sum with $b_{ai}$ in the place of one velocity. $-A$ is the tensor $S(\omega)$ of `head_correction = full`,
wings folded in. The trace in $E_c$ and the finite part of $E_x$ cancel there, because the occupied and the empty states together are
complete: $\sum_{i'}\vert\langle i'\vert e^{iqr}\vert i\rangle\vert^2=1-\sum_a\vert\langle a\vert e^{iqr}\vert i\rangle\vert^2$. What is left of $E_x+E_c$ is

$$
E_\Gamma=\frac1{N_k}\int_0^\infty\!\frac{d\nu}{2\pi}\,\bigl\langle\ln\epsilon(q,i\nu)\bigr\rangle_\Gamma
\tag{RF 21}
$$

and a constant, averaged over the cell of the q grid around Γ. The file adds it to the $E_c$ part. On a coarse grid it matters
more than the other parts. In the displaced silicon cell of [section 10](#accuracy) with $2\times2\times2$ k points its slope is
52 meV/bohr. That of the rest of $E_c$ is −65, and that of $E_x-E_{xc}+E_c$ without it −1.5. It falls as $1/N_k$, and in a
supercell at Γ as one over the number of cells (in a sheet as $N_k^{-3/2}$ on a fine mesh). In the hBN sheet with $3\times3$ k points it is 6 of 81 meV/bohr.

$A$ is a sum over the k points of the deck, so a coarse grid also spoils the term itself: in the silicon cell above it gives a dielectric constant of about 50 instead
of 12 to 13. A small direct gap at Γ gets the weight of a whole cell of the grid. In a GaAs cell
with a DFT gap of 0.07 eV at Γ and $2\times2\times2$ k points the term is 2.4 eV and its slope 11 eV/bohr, against 7 meV/bohr for the
rest of the correction. The slope is the right one of this energy (0.1 % off after extrapolation of the finite differences to a
vanishing step), but the energy means nothing before the grid resolves the band edges.

The slope needs none in $(1+K)^{-1}w$. At fixed $t_\beta=(1+K)^{-1}w_\beta$,

$$
dA_{\alpha\beta}=dH_{\alpha\beta}-dw_\alpha^\dagger t_\beta-t_\alpha^\dagger dw_\beta+t_\alpha^\dagger\,dK\,t_\beta ,
\tag{RF 22}
$$

$H$ the first term of (RF 20). The last one adds a matrix of rank three to $\bar K$ at $q=0$ and goes through sections 5 and 6
with it. The others are sums over pairs of an occupied and a stored empty band. They leave rows on the orbitals, slopes in the
energies, and one in the projectors inside the velocity (`gw.forces.head`). Two things come on top:

* **Omitted bands.** A state far above the gap still has a velocity. What the stored bands leave of $v\vert i\rangle$,
  $\vert r_i\rangle=P\,v\vert i\rangle$ with $P=1-\sum_b\vert b\rangle\langle b\vert$, counts at its mean energy. LorraX's $S$ stops at the stored bands.
* **$\vert r_i\rangle$ stays orthogonal to the stored bands when these move.** Let $\vert\bar r_i\rangle$ be the slope in $\vert r_i\rangle$. Every stored band
  $b$, occupied or empty, then gets
  $-\sum_i\bigl(\langle b\vert v\vert i\rangle^*P\vert\bar r_i\rangle+\langle b\vert\bar r_i\rangle^*\vert r_i\rangle\bigr)$. The second part comes from the wings alone, whose
  slope overlaps with the stored bands. It is small where the wings are, 0.01 % of this slope in the hBN sheet. With it the slope of a small model
  with random orbitals agrees with differences of its energy to $10^{-6}$ (`tests/unit/test_unit_forces_vnl_wire.py`). In 184 atoms
  of hackmanite it changes no component of the RPA force by more than 0.0006 eV/Å.
* **Empty bands follow the atoms through the omitted ones** as well, by one linear solve. They make the static response, and
  a low band that moves with its atom needs high ones for it. Without this the slope is 1.9 % off in silicon and 25 % in the hBN sheet, with it
  0.02 and 0.6 %. Silicon folded to 16 atoms, at Γ alone, gives every atom the same force to $4\cdot10^{-5}$ eV/Å.

## 5 Stored bands {#stored}

All that the stored bands contribute is a sum of separable terms, one per time and per power of the energy:

$$
\frac1{N_k}\sum_q\sum_{n,a}f(\varepsilon_n)\,g(\varepsilon_a)\sum_{\mu\nu}
\langle a\vert F_\mu\vert n\rangle\,Z_{\mu\nu}\,\langle a\vert F_\nu\vert n\rangle^* .
\tag{RF 13}
$$

The matrices $Z$ follow from section 4. For the times and powers of (RF 6) they are sums of the $\bar K_\nu$, for the
Green's function sums of the $S_s$. For the powers that take the stored bands out of the moments they are
$-s_\kappa$. $\Sigma_x$ is one more term, with $Z=-1$ and occupied $a$. At fixed $Z$ two operators hold the rest,

$$
T=\sum_nf(\varepsilon_n)\sum_{\mu\nu}F_\mu\vert n\rangle\,Z_{\mu\nu}\,\langle n\vert F_\nu^\dagger,\qquad
Y=\sum_ag(\varepsilon_a)\sum_{\mu\nu}F_\nu^\dagger\vert a\rangle\,Z_{\mu\nu}\,\langle a\vert F_\mu .
\tag{RF 14}
$$

$T$ acts on the internal bands and $Y$ on the outer ones. (RF 13) is $\sum_ag(\varepsilon_a)\langle a\vert T\vert a\rangle$ and also
$\sum_nf(\varepsilon_n)\langle n\vert Y\vert n\rangle$. Its change is that of the first at fixed $T$ plus that of the second at fixed $Y$.

**The varied leg stays on the grid.** $T\vert a\rangle$ meets a varied orbital $\langle da\vert$, and $Y\vert n\rangle$ meets
$\langle dn\vert$. The interpolation vectors were fitted to products of stored orbitals, and a product with a varied one is
none of them. So this leg keeps all its plane waves, and only the other one is taken at the interpolation points
$r_\mu$ (`bands.StoredBands.act`):

$$
T_k(r,\mu)=\sum_qD_{k-q}(r,\mu)\,A_q(r,\mu),\qquad Y_k(r,\mu)=\sum_qG_{k+q}(r,\mu)\,A_q(r,\mu)^* ,
\tag{RF 15}
$$

with $D(r,\mu)=\sum_nf\,\psi_n(r)\psi_n^*(r_\mu)$, $G(r,\mu)=\sum_ag\,\psi_a(r)\psi_a^*(r_\mu)$, and $A_q$ the fields
times $Z$. The products run on the FFT grid for a few $\mu$ at a time, and an FFT over k does the convolution. An
oscillating term, with a complex time, takes two such products, for itself and for its complex conjugate. Time
reversal turns the second at (k, q) into the first at (−k, −q). If the sum holds q and −q, or they are the same (one or
two k points per direction), and the weights are even in k, both have the same sum, and the code takes one of them
twice. On a wedge of q it takes both. The RPA force has no oscillating terms.

## 6 Omitted bands {#closure}

The closure needs no empty state ([moments](band-tail.md#moments)), and it is a sum over single orbitals,

$$
M_\kappa^{\rm all}=\frac1{N_k}\sum_nw_n\,\langle F\psi_n\vert(H-\varepsilon_n)^\kappa\vert F\psi_n\rangle ,\qquad
\sum_{q,\kappa}{\rm Tr}[s_\kappa M_\kappa^{\rm all}]=\sum_nw_n\,{\rm value}(\psi_n,\varepsilon_n;V,\beta),
\tag{RF 16}
$$

with $w_n=1$ for occupied states and $N_kp_n$ for carriers, $V$ the local potential and $\beta$ the projectors. To get
the second form the code contracts the fields with the $s_\kappa$ first and sums over q. That leaves tables on the FFT
grid and one matrix per atom and power, the same for all orbitals. LorraX's functions of one orbital make up
`value`, and JAX differentiates it with respect to

* the orbital, which gives $\vert Q_n\rangle$ with $dE=\sum_n2\,{\rm Re}\,\langle dn\vert Q_n\rangle$;
* the energy: the same gradient once more, in forward mode. `value` is linear in $\varepsilon_n$, so this slope is
  also the exact difference quotient between two states;
* the potential, which adds to $\bar V(r)$;
* the projectors, which gives $\Pi_A$. $V_{\rm NL}$ does not commute with $F$, so the closure changes when an atom
  moves even if no orbital does.

**The varied leg keeps the whole sphere.** The band tail writes the matrix of an atom in a small basis, made of
occupied orbitals times projectors. A varied orbital, a moved projector or a changed potential is not in that
basis, and large terms cancel between the three. So the varied leg keeps every grid point of the sphere
(`gw.band_tail_fields.half_pull_program`). With both legs in the basis of the band tail the
$E_c$ force is off by 51 % in GaAs, where the projectors hold the Ga 3d shell, and by 2.8 % in silicon.

In the other leg an orbital is, on the sphere of an atom, a sum of a few hundred local functions. They come from two passes over the
occupied orbitals, which are not stored: random sums of the orbitals span the space, and the overlaps with it pick the functions
(`gw.band_tail_moments.LocalFunctions`). At most $10^{-5}$ of the orbitals' weight on a sphere is left out, and the run refuses
$10^{-4}$ (`GATE w_band_tail_orbitals`). With these functions the part of an atom becomes fixed matrices, the same for all orbitals
(`gw.band_tail_electrons.atom_matrices_program`). Only the part on the FFT grid is differentiated orbital by orbital
(`closure_orbital_pull`).

A moment is off by about the orbital weight that the basis drops, its derivative by the square root of that weight.
So the basis may drop only $10^{-5}$, in the forces as in the band tail of $W$ (`band_tail_crystal._KERNEL_TOL`).
Rounding must not drop more. The random functions behind both bases are made orthonormal by a QR decomposition (`band_tail_moments._orthonormal_range`). Their
products with each other would square the sizes and lose what is below $3\cdot10^{-7}$ of the largest. $M_3$ is large, and the trial vectors of section 4 divide
by what is left of it after the stored bands. In a cell of 184 atoms (hackmanite) this moved the RPA forces on the oxygen atoms by up to 0.006 eV/Å, and by 0.009 in a run with an
exciton. A sharper tolerance alone does not show it. With QR the tolerances $10^{-5}$ and $10^{-7}$ agree within 0.0007 eV/Å.
The value that JAX differentiates and the one the energy is made of come from two programs. They agree to
$10^{-6}$ or better (at 60 Ry: MgO $10^{-10}$, NaCl $2\cdot10^{-7}$, silicon $10^{-6}$, a CO molecule $1.5\cdot10^{-6}$; file `forces.h5`, `closure_error`). The run refuses above 1 % of the values of all orbitals, added without their signs (`GATE forces_closure`): those of the hole
and the electron of an exciton nearly cancel, and their sum is no measure.

**One envelope in both programs.** The local functions are the orbitals times the envelope of the projector powers of their atom,
$w(s)=\bigl[\sum_x (b_x(s)/\lVert b_x\rVert)^2\bigr]^{1/2}$ with $b_x$ the projector functions and their products with $h_0$ and $h_0^2$ on the
sphere (`band_tail_moments._envelope_weights`). The force pass makes these powers again, with a program that JAX can differentiate
(`forces.closure._powers_program`), and divides by their envelope. The two envelopes must be the same function. Every row is divided by
its own norm, so a row of padding, which an atom with fewer projector functions than the largest atom of the cell carries, has to be
exactly zero in both. The band tail transforms two real rows at once. Until January 2027 a padding row that shared its transform with
a live row came back as the rounding of that row, $10^{-16}$ of it, and entered the envelope of the local functions with unit norm.
The two values then agreed to $10^{-6}$ (MgO on four GPUs) or $10^{-3}$ (CO) only, and the $E_c$ force on the oxygen atom was off by
0.006 eV/Å of 0.028 in MgO and by 0.05 eV/Å of 3.6 in CO. $E_c$ did not change, because the band tail alone uses one envelope
throughout; quasiparticle levels moved only through the cut of the local functions, which is made by weight under the envelope
(MgO at 60 Ry, one against four GPUs: 0.07 meV near the gap, 0.36 meV for a state 18 eV above the valence band). Rows are transformed in pairs only where the kinetic energy is even on the FFT grid (`_is_t_even`): all grid sizes odd,
or every axis with an even size orthogonal to the others, as in the cubic box of a molecule; not in an fcc or hexagonal cell with
even sizes (silicon, GaAs, NaCl and the hBN sheet at 60 Ry were not affected). Which rows then share a transform depends on the
numbers of projector functions of the atoms of a process: with an even largest number an atom with an odd number was affected in
every run (O with 13 functions next to C with 14), with an odd largest number (Mg with 17 next to O) the force depended on the number
of GPUs. The overlap of the projectors of neighbouring atoms (`w_band_tail_atom_overlap`) counted the same row: 0.014 instead of
0.001 in MgO.

### Spinors {#spinors}

With spin–orbit coupling an orbital has two components $\psi_{is}(r)$ and holds one electron. The fields, $V_{xc}$ of a crystal without
magnetization and all matrices between interpolation points act on both components alike. Pairs sum over them,
$\rho_{ai}=\sum_s\psi_{as}^*\psi_{is}$, and three things change:

* The operators of [section 5](#stored) become blocks $T_{st}(r,r')$. The leg at the interpolation point has a component of its own, so there are two rows per
  point, and four products on the grid instead of one.
* The coupling itself is in $V_{\rm NL}$ alone, as a complex matrix $D^{st}_{xy}$ between the projectors of an atom. It enters $H$, the force of the projectors and
  the powers $C_m^{st}$ in the closure. The functions $\beta_x$ are real, so real and imaginary parts of $f_s$ and $g_t$ obey
  ${\rm Re}\sum f_s^*C^{st}g_t=\sum_{PQ}f_PC'_{PQ}g_Q$ with $C'=\begin{pmatrix}{\rm Re}\,C&-{\rm Im}\,C\\{\rm Im}\,C&{\rm Re}\,C\end{pmatrix}$, and the code differentiates that form.
* Time reversal is $\Theta=-i\sigma_y K$. It turns $\rho_{ai}$ into its conjugate, so one half of every complex term is
  enough as before, and the matrices of $q=-q$ stay real. Moreover, for real time-even weights and real supercell
  potentials, Kramers symmetry relates the spin-down blocks of the orbital sums and back-transformed operators directly to
  the spin-up blocks at $(-k,-G)$, $\tilde G_{dd}(k,G)=\tilde G_{uu}(-k,-G)^*$ and
  $\tilde G_{ud}(k,G)=-\tilde G_{du}(-k,-G)^*$, so `bands.StoredBands.act` and `planewaves._convolution_program` evaluate
  only the two spin-up blocks $(uu,ud)$ and reconstruct $(du,dd)$ by a gather without extra FFTs, halving the spinor rows
  per point and grid products. This shortcut is strictly gated on measured `wfn.trs_holds` (never assumed from
  `nspinor == 2`), `prep.even`, real Hermitian weights, and a $(-k,-G)$-closed sphere (`Convolution.trs_ready`). The
  orbitals cannot be made real at $\Gamma$, however, so the short way of real functions is closed to them.

### The border of the stored bands {#border}

When an atom moves, stored empty bands mix with the omitted ones. The closure over all bands does not notice, but
the stored sums and moments do: a stored band $a$ counts with its exact weight, an omitted one with the cubic polynomial of the tail functional. Let
$\vert O_a\rangle$ be what the terms of the stored bands leave on band $a$, $\sum g(\varepsilon_a)\,T\,\vert a\rangle$ over all times and powers. Then

$$
(H-\varepsilon_a)\vert y_a\rangle=-P\,\vert O_a\rangle,\qquad dE=\sum_a2\,{\rm Re}\,\langle a\vert dH\vert y_a\rangle ,
$$

with $P$ on the omitted bands. One linear solve serves all empty bands, to a residual of $10^{-3}$. Only those less than 0.1 Ry below the highest stored band of
their k are left out, because the first omitted one may lie right above it. The part is 0.3 to 1.3 % of the $E_c$ force in the two-atom cells and 3 % in the MoS₂ sheet,
4.5 % there with 400 instead of 240 stored bands. Without it the error grows with the number of bands. With few stored bands those near the border count as well: in
CO with bands to 35 eV, 34 of the 55 empty ones lie in the last 1 Ry, and without them the $E_c$ force on O is 3.7 instead of 1.7 % off.

### Pairs outside of the interpolation space {#outside}

`rpa_forces_outside = true`. $K$ of (RF 2) is taken between the interpolation vectors. The product of an occupied and an omitted
state is not fitted, and a part of it lies outside of the space $\mathcal P$ that the $F_\mu$ span among the $N_G$ plane waves of the
interaction. Two such products interact there as well, and (RF 1) has them neither in the energy nor in the slope: $E_c$ per two
atoms is then up to 620 meV too high, by an amount that changes with the number of interpolation points. Beyond $\mathcal P$ the
screening is a few per cent, so the second order in the interaction is enough. With $d\mu(x)$ the measure of all transitions
[(BT 1)](band-tail.md#band-tail) between Coulomb-normalized plane waves, $-\tfrac12{\rm Tr}K^2$ and (RF 5) give

$$
E_c^{\rm out}=-\frac{g_s^2}{2N_k}\sum_q\iint\frac{{\rm Tr}[d\mu(x)\,d\mu(x')]-{\rm Tr}[\mathcal P\,d\mu(x)\,\mathcal P\,d\mu(x')]}{x+x'} ,
\tag{RF 23}
$$

the direct second-order energy of all pairs of transitions minus that of the pairs inside $\mathcal P$. The numerator is zero
where one of the two products is fitted, so the sums run over all states, stored or not, and nothing is subtracted for the stored
bands. Completeness leaves the moments of the pair energy $s=x+x'$,

$$
E_c^{\rm out}=-\frac{g_s^2}{2}\,\frac{c_0t_0+c_1t_1+c_2t_2}{1+r},\qquad
t_p=\frac1{N_k}\sum_q\sum_{l+m=p}\binom pl\bigl\{{\rm Tr}[C_lC_m]-{\rm Tr}[\mathcal P\,C_l\,\mathcal P\,C_m]\bigr\},
\tag{RF 24}
$$

with the closures $C_l=\frac1{N_k}\sum_i\langle F\psi_i\vert(H-\varepsilon_i)^l\vert F\psi_i\rangle$ of the occupied states for the local part of
the Hamiltonian: $C_0$, $C_1$, $C_2$ contain the density $\rho$ and the kinetic-energy density
$\tau_{ab}={\rm Re}\sum_i\partial_a\psi_i^*\partial_b\psi_i$ alone. This is the term [(BT 12, 13)](band-tail.md#outside) of the
self-energy with the occupied states in the place of the external one, $E_c^{\rm out}=\tfrac{g_s}2\frac1{N_k}\sum_i\Sigma^{\rm out}_i$, and its
routines make it: the full traces are convolutions of $\rho$ and $\tau$ with kernels on the FFT grid, summed over q once
(`gw.band_tail_outside`), the traces inside $\mathcal P$ come from the closure moments of the local Hamiltonian, which the loop over the
fields returns with 5 more products per field (`gw.band_tail_fields.moment_program`). $c_0+c_1s+c_2s^2$ has the mean of $1/s$ for pair
energies distributed as $q^{-3/2}$ between the boundary of the space, $(t_1/2t_0)^2$ over the largest pair energy of the fields, and that
largest energy. Three things differ from the self-energy. Both electrons start in occupied orbitals, so each pair energy $q$ is broadened
by the variance $\tfrac23(T+T)\,q$ with $T=\tfrac12\int\rho\,\tau_{aa}/\int\rho^2$, the kinetic energy of an occupied orbital where two
of them meet. The density that the next order sees is $g_s\int\rho^3/(\Omega\int\rho^2)$. And the next order itself counts 2/3 as
much: for one pole the third order of $\ln(1+K)-K$ is $\tfrac12K(0)$ of the second, that of $K/(1+K)$ in $\Sigma_c$ is $\tfrac34K(0)$. $r$ is
0.001 (Si) to 0.03 (NaCl) with the interaction up to 60 Ry. Nothing is fitted (`gw.forces.exterior.closed_form`).

**Slope.** $E_c^{\rm out}$ is a function of eight numbers: $t_0,t_1,t_2$ and the grid sums $\langle\rho^2\rangle$, $\langle\rho^3\rangle$,
$\langle\rho\,\tau_{aa}\rangle$, $\langle\rho\rangle$, $\langle\tau_{aa}\rangle$ that set the width and $r$. Each is a functional of
$\rho(r)$ and $\tau_{ab}(r)$ at fixed fields, so

$$
dE_c^{\rm out}=\sum_r\bigl[v(r)\,d\rho(r)+w_{ab}(r)\,d\tau_{ab}(r)\bigr]
\tag{RF 25}
$$

with a local potential and a tensor on the grid. The table that the closure of [section 6](#closure) reads orbital by orbital has exactly
these channels, $\psi^*\psi$ and $\partial_a\psi^*\partial_b\psi$, so the term joins that table and the backward pass goes on as before:
rows on the occupied orbitals, the response problem (RF 18), the ionic force. The full traces and the grid sums give $v$ and $w$
directly, from the convolutions that the energy has made. The traces inside $\mathcal P$ give matrices
$s_0=-2(g_0C_0+g_1C_1+g_2C_2)$, $s_1=-2(g_1C_0+2g_2C_1)$, $s_2=-2g_2C_0$ per q, $g_p=\partial E/\partial t_p$, which go through the pull of
the fields once more; of that second table only the channels without the orbital function $-V_{\rm NL}\psi$ are kept, which is what
reading with the local Hamiltonian means. The polynomial changes with the orbitals as well, through the boundary of the space, the
width and $r$: $E_c^{\rm out}$ goes roughly as $t_0^2/t_1$, and a slope at fixed $c_p$ would be wrong by as much as it is large. The
code takes $\partial E/\partial(\text{number})$ by differences of the closed form. The term depends neither on the energies of the orbitals nor on
the potential or the projectors, so no other part of (RF 4) changes. The kernels of the full traces are made even in $r$ before: over
a wedge of q without the opposite of each, the energy is the same and the slope is not.

As everywhere in the pass, the slope is taken at fixed $F_\mu$. $E_c$ between the fields and $E_c^{\rm out}$ both depend strongly on
$\mathcal P$, their sum weakly; when the atoms move and $\mathcal P$ follows them, the two changes cancel in second order. The slope of either
part alone is therefore not the derivative of that part by finite differences; the sum of both is that of the sum.

**Measured.** Two-atom cells with displaced atoms: four crystals with $2\times2\times2$ k points, an hBN sheet ($3\times3$ k points, truncated
interaction) and a CO molecule in a box of 10 bohr (Γ); 60 Ry for the orbitals and for the interaction (CO: interaction to 30 Ry), stored
bands to 35 to 61 eV. The reference has no interpolation and all final states of a 120 Ry sphere (CO: 90 Ry) around the occupied orbitals of
the run, which is what the closure counts. $E_c$ minus the reference in meV, without and with the term, mean of two point sets (one at 200
in Si, hBN and CO):

| interpolation points per occupied band | Si, 47 bands | MgO, 32 | NaCl, Na 2s2p, 49 | GaAs, Ga 3d, 53 | hBN sheet, 49 | CO, 61 |
|---|---|---|---|---|---|---|
| 50 | 282 → 15 | 343 → 67 | 489 → 95 | 491 → 171 | 501 → 72 | 498 → 147 |
| 100 | 124 → 6 | 136 → 65 | 384 → 92 | 337 → 180 | 172 → 59 | 278 → 148 |
| 200 | 69 → 4 | 102 → 64 | 348 → 89 | 311 → 179 | 131 → 57 | 257 → 147 |
| functions in $\mathcal P$ of the plane waves, at 100 | 400 of 2,111 | 400 of 978 | 470 of 2,363 | 599 of 2,399 | 389 of 3,224 | 339 of 2,776 |

With the term the energy hardly depends on the number of points any more: between 100 and 200 points per occupied band it changes by at most
5 meV from five stored bands per occupied band on and by 9 meV below (all six systems, 3 to 20 bands per occupied band, except CO with 150
bands: 31 meV), between 50 and 100 by up to 26 meV as long as there are at least four points per stored band. What is left is the same for
every point set and falls with the stored bands (MgO 219, 144, 86, 65, 42, 29 meV with 11, 15, 24, 32, 49, 79 bands): the closure of the
omitted bands itself, whose four moments give a lower bound of their response. Where $\mathcal P$ holds every plane wave of the interaction the term is
zero and no force changes in any printed digit (NaCl with the interaction cut at 8 Ry, $-8\cdot10^{-5}$ meV; Si, MgO and GaAs at 20 Ry).
NaCl at 20 Ry with 400 points has 13.9 meV outside, and $E_c$ with them is 75.8 meV above the reference, against 75.1 meV with 800
points, where 0.3 meV are outside.

Error of the $E_c$ force along the relative coordinate of the two atoms, in per cent of the exact one (Si 0.156, MgO 0.028, NaCl 0.014,
GaAs 0.080, hBN 0.155, CO 5.69 eV/Å), 100 points per occupied band, without → with the term; then the distance between the forces of two
point sets on the atom with the hardest shell, eV/Å:

| | Si, 47 bands | Si, 80 | MgO, 32 | MgO, 79 | NaCl, 49 | NaCl, 65 | GaAs, 53 | GaAs, 108 | hBN, 49 | hBN, 80 | CO, 61 | CO, 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| error, % | 1.4 → 1.2 | 0.4 → 0.1 | 6.5 → 0.9 | 4.3 → 1.5 | 24.6 → 3.5 | 29.0 → 4.1 | 1.1 → 0.8 | 0.8 → 0.3 | 1.4 → 1.5 | 0.6 → 0.5 | 1.3 → 0.5 | 1.0 → 0.2 |
| two point sets | 0.0006 → 0.0000 | 0.0010 → 0.0004 | O: 0.0037 → 0.0001 | 0.0040 → 0.0015 | Na: 0.0099 → 0.0010 | 0.0112 → 0.0012 | Ga: 0.0025 → 0.0008 | 0.0017 → 0.0006 | N: 0.0033 → 0.0002 | 0.0028 → 0.0011 | O: 0.0021 → 0.0025 | 0.0173 → 0.0197 |

In CO the error falls from 0.076 to 0.027 eV/Å with 61 bands and from 0.058 to 0.012 with 150. These numbers of CO and those in the table
were measured before the repair of the padding rows ([section 6](#closure)). With the repair, 61 bands and 100 points per occupied band
(one point set) give 0.042 eV/Å (0.74 %) without the term and 0.043 eV/Å (0.76 %) with it: along the bond the term no longer lowers the
error there; on the atoms it moves it from O (0.049 → 0.042 eV/Å) to C (0.037 → 0.044 eV/Å), and the sum of the two $E_c$ forces, which
should vanish, falls from 0.016 to 0.008 eV/Å. With 150 bands the term lowers the error from 0.052 eV/Å (0.91 %) to 0.012 eV/Å (0.20 %),
on C from 0.063 to 0.009 and on O from 0.042 to 0.019 eV/Å: with 61 bands the error that stays is that of the bands. In the hBN sheet it does not change at 100
and 200 points per occupied band, where it is that of the bands (15, 7, 3.6, 1.5, 0.5 % with 16, 25, 32, 49, 80 bands), and falls at 50
points (49 bands: 7.4 → 2.4 %).

The errors that stay are those of the bands: MgO with 11 and 15 bands (13 to 30 % with and without the term), Si with 15 and 23 and the hBN
sheet with 16 and 25 do not improve, and MgO with 49 bands stays 5 to 6 % off (3.5 % with the interaction cut at 20 Ry, where nothing is
outside). With fewer than four points per stored band the fit of the stored products fails, and the term does not help either (CO with 150
bands and 250 points: 0.8 → 1.9 %). The sum of the $E_c$ forces over the atoms, which the fixed fields leave, falls as well where the bands
allow it (NaCl, 49 bands: 0.006 → 0.001 eV/Å).

The slope was tested at fixed fields by the weights of the orbitals: the term's energy with the weight of one occupied band changed by
$\pm1$ % in the orbital tables, against what the closure pass reads for that band from the term's table alone. In MgO (32 bands, 400
points) the four bands agree to $1.4$ to $4.3\cdot10^{-8}$, in NaCl (49 bands, 800 points) the eight to $10^{-7}$ or better, in the hBN
sheet the four to $3\cdot10^{-8}$, in CO the five to $4\cdot10^{-7}$. Differences of the printed energies of displaced cells are no test
of it, and none of the pass as a whole: with the same points in every cell the space $\mathcal P$ and the error of the fit move with the
atoms. In that MgO cell $E_c$ over $\pm0.1$ bohr gives 10.69 meV/bohr along x where the slope is 12.10 and the exact derivative 12.17;
with the term 13.14 against 12.24.

Two-component orbitals take the same path: silicon written as spinors in random directions gives the term ($-34.8$ meV with the interaction
up to 25 Ry, 388 functions of 572 plane waves) and all forces of the scalar run in every printed digit, and an MoS₂ sheet with spin–orbit
coupling has $-0.40$ meV outside with the interaction cut at 20 Ry (860 functions of 1,326 plane waves), $-0.01$ meV at 12 Ry and
$-0.004$ meV at 8 Ry, where the space is complete. On four GPUs the term and its part of the forces are those of one GPU to the printed
$10^{-6}$ eV/Å (Si, MgO, NaCl, hBN, CO).

The term costs 5 more products per field where the closure moments are made and one more pass of the fields in the closure: 2 s of 52 s
in silicon with 3,000 points.

## 7 States and energies follow the atoms {#following}

First-order perturbation theory turns the changes of a state and of its energy into $dH$:
$\vert dn\rangle=\sum_{m\ne n}\vert m\rangle\langle m\vert dH\vert n\rangle/(\varepsilon_n-\varepsilon_m)$ and
$d\varepsilon_n=\langle n\vert dH\vert n\rangle$. Inside a set of states a sum
$\sum_nf(\varepsilon_n)\langle n\vert O\vert n\rangle$ therefore changes by

$$
\sum_{mn}\Theta_{mn}\langle n\vert dH\vert m\rangle,\qquad
\Theta_{mn}=O_{mn}\,\frac{f(\varepsilon_m)-f(\varepsilon_n)}{\varepsilon_m-\varepsilon_n},\qquad
\Theta_{nn}=O_{nn}\,f'(\varepsilon_n) ,
\tag{RF 17}
$$

which is $\vert\chi_n\rangle=\tfrac12\sum_m\Theta_{mn}\vert m\rangle$ in (RF 4). In the closure the operator itself depends on
$\varepsilon_n$, and $\Theta_{mn}=(\langle m\vert Q_n\rangle-\langle n\vert Q_m\rangle^*)/(\varepsilon_n-\varepsilon_m)$. Where two energies agree, the
derivative takes the place of the quotient.

| states | mix with | treatment |
|---|---|---|
| occupied, outer | each other | (RF 17) |
| occupied, outer | all empty states | source $\vert R_i\rangle$ of the [response problem](#response) |
| stored, internal | each other | (RF 17) with $O=T$ |
| occupied, internal | omitted bands | source $\vert R_i\rangle$ |
| stored and empty, internal | omitted bands | [one linear solve](#border) |
| carriers | all bands | [on their page](exciton-forces.md#following) |

## 8 One response problem for all atoms {#response}

$\vert di\rangle$ in (RF 4) depends on $dH$, and $dH$ on the density that the $\vert di\rangle$ make. Forwards, this is one linear
problem per atom and direction. Backwards, it is one problem for all, for the z-vector $\vert z_i\rangle$ (`meanfield.MeanField.relax`):

$$
(H-\varepsilon_i)\vert z_i\rangle+\frac{g_s}{N_k}P_eK_{\rm Hxc}[n_z]\vert i\rangle
=-P_e\Bigl\{\vert R_i\rangle+\frac{g_s}{N_k}\bigl(K_{\rm Hxc}[n_e]+K_{xc}[\bar V_{xc}]\bigr)\vert i\rangle\Bigr\} .
\tag{RF 18}
$$

$P_e$ projects on the empty states. $K_{\rm Hxc}[n]$ is the first-order Hartree and xc potential of $n(r)$ electrons per
grid point, a density $n/\delta\Omega$: JAX's directional derivative of LorraX's potential. $K_{xc}$ is its xc part.
$n_z=2\,{\rm Re}\sum_i\psi_i^*z_i$ is the density of the unknowns, and $n_e=\bar V+2\,{\rm Re}\sum_n\psi_n^*\chi_n$ the one that the
slope already contains. The operator is symmetric, and positive if the DFT ground state is stable, so
conjugate gradients solve it. What is left is the ionic potential, with $V_{\rm loc}$ its local part:

$$
\begin{aligned}
dE&=\sum_r(n_e+n_z)\,dV_{\rm loc}+\sum_n2\,{\rm Re}\,\langle n\vert dV_{\rm NL}\vert\chi_n\rangle
+\sum_i2\,{\rm Re}\,\langle i\vert dV_{\rm NL}\vert z_i\rangle\\
&\quad+\sum_r\bigl(\delta\Omega\,K_{xc}[n_e+n_z+\bar V_{xc}]+\bar\rho\bigr)\,d\rho_{\rm core}+\sum_A\Pi_A\cdot dR_A .
\end{aligned}
\tag{RF 19}
$$

JAX differentiates $V_{\rm loc}$ and $\rho_{\rm core}$ in the positions, once for all atoms, and a projector moves by a phase.
So this is the ionic force on a charge: the one that exchange, correlation and carriers move, after the other
electrons have relaxed around it. With crystal symmetry the code averages the result over the space group.

## 9 Cost {#cost}

$N_\mu$ interpolation points, $N_G$ plane waves of an orbital or a field, $N_r$ points of the FFT grid, $N_o$ occupied
bands and $N_b$ stored ones all grow with the size $N$ of the cell.

| step | work | for each |
|---|---|---|
| fields, closure moments | $N_\mu^2N_G+N_\mu N_r\log N_r$ | q |
| stored bands, forwards | $N_\mu^2N_b$ | k, time |
| $K$, $S$, $\bar K$, tail | $N_\mu^3$ | q, frequency |
| stored bands, backwards | $N_\mu^2N_G+N_\mu N_GN_b+N_b^2N_G$, and $5N_\mu$ transforms | k, time |
| closure, backwards | $N_\mu^2N_G+N_\mu N_r\log N_r$; $N_oN_r\log N_r$ | q; k |
| response of the ground state | $N_o^2N_G$, and $H$ on $N_o$ orbitals | k, step of the solver |

Together this is $O(N^3N_k)$, plus $N^2N_k\log N_k$ for the convolutions over k. No matrix in $G,G'$ is formed, and
nothing is stored for pairs (k, q). Where every k equals its opposite, as in a large cell at $\Gamma$, the fields and all sums
over orbitals are real functions. The stored bands then run in real arithmetic, which takes a quarter of the operations in
the largest product and half in the others, and two points share a transform.
A carrier deeper than $0.75\,E_{\rm gap}$ has [complex times](exciton-forces.md#rule), and of each term only one of two conjugate halves is summed. What its stored bands have to follow is then a complex function. Only the
real part meets $dH$, and the linear solves take that part before they go on with real rows.

The lowest exciton of a defect in hackmanite at $\Gamma$, 14 frequencies, without the ground state, `memory_per_device_gb = 60`, on A100 with 80 GB,
in seconds (30 December 2026):

| atoms | $N_\mu$ | $N_o$ | $N_b$ | GPUs | tables, fields, moments | $K$, $S$, tail | stored bands | omitted bands | responses | all |
|---|---|---|---|---|---|---|---|---|---|---|
| 184 | 12,800 | 543 | 1,814 | 4 | 71 | 44 | 67 | 101 | 28 | 312 |
| 368 | 20,000 | 1,087 | 3,628 | 16 | 71 | 60 | 100 | 101 | 71 | 403 |

Matrix products run at about three quarters of the speed of a single one there. The omitted bands and the fields are limited by the memory bandwidth of the GPU:
transforms, and the products of fields and tables point by point.

The MoS₂ sheet of 108 atoms at $\Gamma$ ($N_\mu=28368$, $N_o=468$, $N_b=4212$) on 16 A100 with 80 GB, `memory_per_device_gb = 70`, in seconds,
with the code of 28 December and thus without what came after it:

| part | frequencies | $K$, $S$, tail | stored bands | omitted bands | cell around Γ | all |
|---|---|---|---|---|---|---|
| fields, moments, tables, sums of $\chi^0$ | | | | | | 75 |
| ground state | 16 | 154 | 58 | 30 | 28 | 290 |
| lowest exciton level | 17 | 205 | 121 | 47 | | 390 |

The matrices of one frequency are the largest part. On one node their products run at 15 TF/s per GPU, on these 16 GPUs at 6 to 8, because the
panels have to travel. The exciton part also fits on one node (peak 74 GB per GPU, 400 GB on the host). It is slow there: the matrices took more than 9 minutes, 7.5 by count,
because they wait on the host in between. Carriers deeper than $0.75\,E_{\rm gap}$ add the points next to the real axis and take several times as long as the
ground state.

**Memory.** Only the sums per time and power wait between the stages, forwards and backwards: for $N_\tau$ times
$2N_\tau+18$ matrices $N_\mu^2$ per q, 14 of them for the factor of the Coulomb matrix, the moments and their pulls. Carriers
add $2N_{\rm line}+19$ (channels of the internal line, moments, and near-axis response). `gw.stage_inventory.forces_plan`
prices all four sub-stages (`forces.orbitals`, `forces.matrices`, `forces.bands`, `forces.closure`) in `MemoryPlan`.
Four memory-wall controls keep peak HBM bounded: `prep.fields` streams through a `QStore` when device memory is tight (Wall F1);
`MeanField` builds its ground-state potentials once (including `energy_pseudo_dir` with `allow_fallback=False`) and keeps `psi`
lazy until Sternheimer CG (Wall F2); `matrices.frequency_stage` streams one face at a time via `pull_sink`/`value_sink` with live
`_can_pack_mm` packing (Wall F3); and closure differentiation shrinks its FFT tape while fixed-matrix `atom_matrices_program`
evaluates atoms in one orbital pass (Wall F4).
All matrices are split over the ranks. The moments wait on the host. The others stay on the devices if 40 % of the budget and room for 60 matrices are left there, else in
host memory, and on disk where that is full. There the matrices of the frequencies wait as they are, and are mixed into those per time
and power on the devices once all of them are done (`Stack.settle`). They are real,
half the size, if every q equals its opposite under time reversal. The matrices of the frequencies are mixed from them and added
back as many at a time as the room allows; with carriers one frequency works on about 45 matrices at once, which sets the
smallest number of GPUs.

**What derivatives need at the same time.** The energy is a sum over frequencies, so each one can go backwards as soon as its energy is there: the
chain rule keeps no matrix of a frequency for later. Between the stages it keeps the matrices per time and power and their slopes, and
these are read once each. The table is for the lowest exciton of 368 atoms (20,000 points, 3,628 real bands, 296,293 plane waves at $\Gamma$),
where one matrix $N_\mu^2$ has 3.2 GB; GB over all GPUs, sizes as measured.

| array | GB | when it has to be on the GPUs | where it is else |
|---|---|---|---|
| fields $F$ | 47 | stored bands, omitted bands: all of it, every $Z$ mixes all points | host |
| one frequency: $K$, its factor, $S$, products; trial vectors and moments of the omitted bands | 147 | screening, one frequency at a time | |
| matrices per time and power: $\chi^0$ 14, line of the carriers 12, their slopes 14 and 17 | 182 | one at a time | host |
| those of the frequencies done, 2 each | 90, 230 with 36 frequencies | not at all | host |
| moments of the omitted bands 16, their slopes 10 | 83 | one at a time | host |
| stored bands: complex rows, real rows, values at the points | 28 | stored bands; one of the two kinds of rows is enough (9 GB) | host |
| slopes of the stored and occupied bands | 28 | stored bands; half as real rows | host |
| results of four weights at once | 45 | stored bands; one after the other 11 | |
| atoms: local functions, bases, projectors | 47 | omitted bands | host |
| pull of the fields onto the atoms | 86 | omitted bands; in parts, each a further pass over the fields | |
| occupied orbitals on the FFT grid | 45 | responses; in parts, with more transforms | made again |

Most of this goes with the number of GPUs, the work tiles (10 to 15 GB per GPU) do not. The omitted bands need the most at the same time. The
program takes what it finds, because larger parts are faster; `memory_per_device_gb` sets how much. Peak per GPU and seconds, with the same forces:

| atoms | GPUs | budget | peak | seconds |
|---|---|---|---|---|
| 184 | 4 | 60 GB | 63 GB | 310 |
| 184 | 4 | 40 GB | 41 GB | 378 |
| 184 | 4 | 35 GB | 37 GB | 391 |
| 368 | 16 | 60 GB | 42 GB | 403 |
| 368 | 16 | 25 GB | 31 GB | 540 |
| 368 | 4 | 50 GB | 78 GB | 1,596 |

At most 1.2 times the time thus needs about 41 GB per GPU for 184 atoms on four GPUs and 36 GB for 368 atoms on sixteen. Counting only what the
table asks for at the same time gives 30 and 20 GB; the rest is parts that are larger than they must be, and memory between them.

## 10 Accuracy {#accuracy}

The reference is the derivative of the same energy by finite differences. Two-atom cells with displaced atoms,
$2\times2\times2$ k points or a similar grid:

| cell | $E_c$ | $E_x-E_{xc}$ | sum of the $E_c$ force over the atoms |
|---|---|---|---|
| Si | 0.07 % | 0.17 % | 0.00 meV/bohr |
| GaAs with Ga 3d | 0.64 % | 0.33 % | 0.14 meV/bohr |
| hBN sheet, truncated Coulomb interaction | 1.85 % | 0.76 % | 0.18 meV/bohr |
| MoS₂ sheet, spin–orbit coupling, 240 bands | 0.45 % | 0.3 % | 0.3 meV/bohr |
| the same with 400 bands | 0.43 % | 0.4 % | 0.2 meV/bohr |

The references of $E_c$ are converged in the frequency rule (64 points in GaAs, where 32 points are 1.0 meV/bohr off, and 48 in Si).

These are shares of each part. Without the cell around Γ the two parts nearly cancel in Si and GaAs: 3.7 and 6.4 meV/bohr are left, against
DFT forces of 335 and 202, and the errors of 0.1 and 0.9 meV/bohr are 4 and 13 % of that. In hBN the sum is 205 meV/bohr, 2.4 off.

The reference for MoS₂ is a separate program with all 10,444 states per k point and plane waves in place of the interpolation vectors: 50 Ry, fully
relativistic pseudopotentials, $3\times3$ k points, all atoms displaced, slopes along four coordinates. Take such references, not differences of LorraX's own
energies. The error of the interpolation moves with the atoms: with 1145 points it changes these differences by 6 meV/bohr, that of the
force by 0.1. Silicon orbitals written as pairs of spinors in random directions give the forces of the scalar run in every printed digit.

With half as many interpolation points (900 in GaAs, 600 in hBN, about 100 to 150 per occupied band) the $E_c$ force is
0.17 and 1.50 % off, that of $E_x-E_{xc}$ 0.85 and 0.70 %. In an MoS₂ sheet, 61 points per occupied band instead of 121 change
the $E_c$ force by 1.6 % and that of $E_x-E_{xc}$ by 0.15 %. [Carriers](exciton-forces.md#accuracy) are 0.5 % off in the median.

**Localized atoms need many points and bands.** The crystals above have 100 to 300 interpolation points per occupied band and stored bands up to 42 to 87 eV. Large cells
get far less, and the oxygen atoms suffer first. In an MgO cell with the oxygen displaced by 0.15 bohr ($2\times2\times2$ k points, 30 Ry for the orbitals and the Coulomb
interaction, 14 stored bands) the exact $E_c$ force on each atom alone is known, 0.031 eV/Å on O. The error is

| interpolation points per occupied band | on O, eV/Å | on Mg, eV/Å |
|---|---|---|
| 35 | 0.018 | 0.003 |
| 75 | 0.005 | 0.005 |
| 250 | 0.004 | 0.004 |

Three other sets of 35 points per band, chosen for pairs of an occupied and an empty band, are 0.016 to 0.032 off, and energies with points that move with their atoms have no
better slopes. In 184 atoms of hackmanite with 543 occupied bands, where the $E_c$ force on O is 0.58 eV/Å (rms), nothing is exact, but the changes tell how far
it is from converged:

| change | rms of the change on O, eV/Å | Na | S | Al and Si |
|---|---|---|---|---|
| 12,800 → 25,600 points, 1,814 bands (up to 32 eV) | 0.037 | 0.033 | 0.028 | 0.005 |
| 1,814 → 3,628 bands (up to 58 eV), 12,800 points | 0.052 | 0.035 | 0.031 | 0.007 |
| the same with 25,600 points | 0.036 | 0.012 | 0.009 | 0.002 |

In the cell with 46 atoms (135 occupied bands, 600 stored ones up to 38 eV, $2\times2\times1$ k points, 60 Ry, atoms displaced) two sets with 100 points per occupied band serve as the reference. Differences of the $E_c$ force from their mean, rms in eV/Å:

| points per occupied band | share of the plane waves of an orbital | functions kept | O | S | Al, Si | Na |
|---|---|---|---|---|---|---|
| 25 | 0.09 | 3,375 of 3,375 | 0.055 | 0.066 | 0.004, 0.008 | 0.08 |
| 50, two sets | 0.18 | 5,773 and 5,826 of 6,750 | 0.013 | 0.012 | 0.003, 0.004 | 0.03 |
| 100, two sets against each other | 0.36 | 7,730 and 7,749 of 13,500 | 0.008 | 0.003 | 0.001, 0.001 | 0.03 |
| size of the force | | | 1.09 | 0.43 | 0.14, 0.19 | 0.09 |

With 50 points per occupied band the force on O is 1.2 % off. On Na, with its 2s and 2p electrons, two sets differ by 0.03 eV/Å whatever their number. $E_x-E_{xc}$ changes by at most 0.005 eV/Å from 50 to 100.

Points and bands have to grow together. The interpolation is fitted to pairs with all stored bands, and with twice the bands on the same 12,800 points $E_x$ is off by 10 eV instead of 0.4.
With 25,600 points the step takes 293 s on 16 A100, with 12,800 it takes 240 s on 4. One node with 256 GB of memory does not hold 25,600.

In a CO molecule (box of 10 bohr, 50 Ry, 30 Ry for the Coulomb interaction, 5 occupied bands, 1500 points) everything is known exactly. Along the bond the $E_c$ force on O is 5.68 eV/Å and that of
$E_x-E_{xc}$ is −4.26:

| stored bands up to | error of the $E_c$ force on O, eV/Å | on C, eV/Å |
|---|---|---|
| 17 eV (20 bands) | 0.24, 4.3 % | 0.38 |
| 30 eV (40 bands) | 0.16, 2.7 % | 0.11 |
| 35 eV (60 bands) | 0.10, 1.7 % | 0.10 |
| 46 eV (90 bands) | 0.08, 1.4 % | 0.10 |
| 62 eV (150 bands) | 0.07, 1.3 % | 0.08 |

With 600 points instead of 1500 the third row is 0.13 and 0.12. $E_x-E_{xc}$ is right to 0.01 to 0.03 eV/Å in all of them.

**Conservation of energy.** The same molecule, its bond along a face diagonal, starts at rest at 1.222 Å, 0.08 Å longer than in equilibrium. Newton's equations are solved with these forces by velocity Verlet in steps of 0.5 fs for
17 fs, one period. Every step has a DFT run, interpolation points and a force pass of its own, with the same numbers of points, bands and frequencies. The bond runs between 1.222 and 1.076 Å, and the atoms have up to 0.28 eV of kinetic
energy. Changes of the total energy, in meV:

| stored bands up to | largest | rms | after one period | of the largest: time step | $E_x-E_{xc}$ | $E_c$ |
|---|---|---|---|---|---|---|
| 62 eV (150 bands) | 4.8 | 1.8 | 2.2 | 2.5 | 2.3 | 3.9 |
| 35 eV (60 bands) | 12.2 | 2.2 | 4.2 | 2.5 | 1.1 | 12.1 |

Largest and last are counted from the first step, the rms from the mean. The last three columns are the largest contributions, not all at the same time: what the integrator does with exact forces, and the energy of each part against the work of its own force. The points are
chosen anew at every step, and two sets for the same geometry give values of $E_c$ that differ by 2 meV. That scatter, once 6 meV from one step to the next, is most of what remains. With a time step of 1 fs the integrator alone would change the energy by 10 meV, with 2 fs by 31.

**The same number of functions in every fit** (`zeta_rank`) removes most of the scatter. The cutoff `zeta_rcond` keeps another number $N$ for every set of points, and each function more lowers $E_c$ by about $A/N^2$, $A=0.613\ {\rm eV}\,N_{el}^2$ with $N_{el}$ electrons
([total energies](#total)). At the geometries of the two trajectories, with the same points:

| stored bands up to | functions kept | rms of $E_c$ about a smooth curve, meV | largest change of the total energy, meV |
|---|---|---|---|
| 62 eV (150 bands) | 831 to 902, then always 820 | 1.05, then 0.61 | 4.8, then 2.6 |
| 35 eV (60 bands) | 476 to 507, then always 470 | 1.49, then 0.46 | 12.2, then 3.0 |

In the cell with 46 atoms two sets of 50 points per occupied band differ by 136 meV in $E_c$, and by 8 meV if both keep 5,700 functions. The forces do not notice: on O they change by 0.001 eV/Å, and those on Na scatter as before.

**What the trial vectors of the omitted bands contribute.** They are made from moments with a [regular part](band-tail.md#regular) of 1 %, so the functional is not
quite stationary in them, and their change with the atoms would add to the slope (RF 11a). The code holds them fixed, and the
[repairs](band-tail.md#consistent) of $M_3$ and $M_0$ as well. The switch `gw.forces.matrices.FOLLOW_TRIAL` adds the change of the trial vectors, but not that of the
repairs. The forces do not get closer to the exact ones with it:

| error against exact forces | trial vectors fixed | with their change |
|---|---|---|
| $E_c$, Si | 0.07 % | 0.08 % |
| $E_c$, GaAs | 0.64 % | 0.68 % |
| $E_c$, hBN | 1.85 % | 1.95 % |
| $E_c$, MoS₂ with spin-orbit coupling, rms of four components of 279 meV/bohr | 1.31 meV/bohr | 1.43 meV/bohr |
| exciton of CO (60 bands), 9.34 eV/Å | +0.27 % | +0.20 % |

What remains comes from the closure and the interpolation. In 184 atoms of hackmanite the complete slope, repairs included, changes the force on O by 0.005 eV/Å (rms) and that on the two
S atoms by 0.025, and the step takes 8 % longer. Between a regular part of 1 and 0.3 % $E_c$ changes by 0.45 eV there and the force on O by 0.012 eV/Å (rms), with the complete slope by 0.015;
on S it is 0.03 and 0.16. The force of an exciton in a cell of the same size moves by 0.0004 eV/Å (rms) and at most 0.006.

The forces sum to zero if the energy does not change when all atoms shift together and if its derivative is complete. Rank 0 prints the net sum $\vert\sum_A F_A\vert$, its per-atom value, and the per-atom RMS error $\sqrt{\frac{1}{3N_{\rm at}}\sum_\alpha(\sum_A F_{A\alpha})^2 / N_{\rm at}}$ as a fraction of the RMS force (`driver.check_net_force`, warning above 5 %), and the code does not remove it. In a
two-atom silicon cell, in its supercells and in an MoS₂ sheet it vanishes by symmetry and tests nothing; the sums for GaAs and hBN above are to be read against $E_c$ forces of 87 and 83 meV/bohr. Cells folded from the small ones and with their atoms in another order
give the $E_c$ force of the small cell on every atom to 0.06 % (Si, 16 atoms), 0.6 % (GaAs, 16 atoms) and 0.13 % (MoS₂, 108 atoms at $\Gamma$ against 3 atoms with
$6\times6\times1$ k points and 12 symmetry operations), that of $E_x-E_{xc}$ to 0.02 % or better. The two larger numbers are from a time when all bands within 1 Ry of the
[border](#border), which are not the same in both cells, were left out of its solve. One and four GPUs agree to all printed digits, and in hBN with $3\times3\times1$ k points the wedge
of 5 q gives the forces of all 9 to 0.001 meV/bohr.

### Total energies {#total}

$E_c$ converges much more slowly with the interpolation points than its derivative. For short waves one needs only the second order of (1), with
$\chi^0(G,i\nu)=-2n\,\epsilon_G/(\epsilon_G^2+\nu^2)$, $\epsilon_G=G^2/2$ in Hartree units, the free electrons of the local density $n$:

$$
\Delta E_c=-\frac1{4\pi}\int_0^\infty d\nu\sum_{G>G_c}\Big(\frac{4\pi n}{\epsilon_G^2+\nu^2}\Big)^2=-\frac43\int d^3r\,\frac{n(\mathbf r)^2}{G_c(\mathbf r)^3}
=-\frac2{9\pi^2}\int d^3r\,\frac{n(\mathbf r)^2}{\varrho(\mathbf r)} ,
$$

where $\varrho$ is the density of the points and $G_c^3=6\pi^2\varrho$ the wave vector up to which so many functions reach. Points that follow the electrons, $\varrho\propto n$, make this smallest:

$$
\Delta E_c=-\frac2{9\pi^2}\,\frac{N_{el}^2}{N_\mu}\ {\rm Hartree},
$$

which holds no geometry at all. That is why energies at equal $N_\mu$ can be compared. In a cell with 270 electrons (hackmanite, 46 atoms) this smallest value is 45,000 eV over $N_\mu$; between 7100 and 8600 points
five geometries follow $A/N_\mu$ with $A=57{,}000$ eV and a scatter of 1.5 %. So 6.6 eV of 415 are missing at 8581 points, and about 0.1 eV of their differences. The forces of the same runs differ by 0.007 eV/Å.
The closure above the stored bands has an error of its own, 5 meV per band at 55 eV in this cell, so their number has to be equal, too.

## 11 Limits {#limits}

| the run needs | else |
|---|---|
| `w_band_tail = true` and all that it needs: a one-shot RPA run with `compute_mode = tangential`, a PBE start without +U, time reversal, one spin channel | `GATE forces_need_band_tail`, `w_band_tail_*`, `GATE forces_spin`, `GATE forces_trs` |
| `sys_dim` in `{2, 3}` and `head_correction` in `{full, off}` | `GATE forces_sys_dim`, `GATE forces_head_policy` |
| nonmagnetic spin–orbit coupling (`nspinor = 2` with time reversal) | `GATE forces_magnetic_soc` |
| every band full or empty, and a stored-band edge that does not split a degenerate multiplet | `GATE forces_insulator`, `GATE forces_multiplet_split` |
| a k grid that contains Γ | `GATE forces_kgrid` |
| norm-conserving pseudopotentials with nonlocal projectors | `GATE forces_projectors` |
| a DFT ground state that is a minimum on the k grid of the WFN: the SCF run on the same grid | `GATE forces_response` |
| a positive Coulomb matrix; $1+K$ and the moments of the omitted bands positive | `GATE forces_coulomb`, `forces_finite` |
| the closure's two values within 1 % | `GATE forces_closure` |
| valid `nlcc` / `kin_ion.h5` core-XC provenance, `level_shift` on complete occupied multiplets, and matching projectors/core charges under `energy_pseudo_dir` | `GATE nlcc`, `GATE kin_ion_nlcc`, `GATE level_shift`, `GATE forces_energy_pseudos` |
| `force_frequencies` at least 0, `gw_density_state` at least 1; `rpa_forces` or `gw_density_file` with `forces_only` | `GATE forces_values`, `forces_only` |

* The forces of the DFT run are in neither file.
* With `head_correction = off` the [cell around Γ](#head) is left out. The parts for $E_x-E_{xc}$ and $E_c$ in the file mean something
  only together: each of them lacks a large term that cancels in the sum.
* `common.fourier_plan.LocalFourierPlan._call_ffi` wraps pruned and native FFI Fourier plans in
  `jax.custom_derivatives.linear_call` with a cached transpose plan, so reverse-mode differentiation of the closure runs
  with pruned 11/15 FFTs on both CUDA and ROCm FFI legs rather than requiring full-box XLA plans.
