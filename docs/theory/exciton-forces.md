# Forces of excited electrons and holes {#exciton-forces}

`gw_density_file` writes minus the gradient of the energy of excited electrons and holes. With the file of a BSE run
that is the energy of its excitons, one or a mixture. With weights alone it is the sum of the GW energies of the
chosen bands, without exchange and attraction between electron and hole. The backward pass, the symbols and
the equations (RF n) are those of [Forces from one backward pass](rpa-forces.md).

Code: `gw.forces.quadrature` (the rule of section 2), `gw.forces.matrices.near_axis_stage` (section 3),
`gw.forces.energies.carrier_energy`, and for section 5 `bse.bse_gradient` and `gw.forces.kernel`. From deck to file:
[how-to](../how-to/forces.md#excited).

## 1 What the weights mean {#weights}

$$
J=\sum_np_n\,E^{GW}_n,\qquad
E^{GW}_n=\varepsilon_n+\langle n\vert\Sigma_x+\Sigma_c(\varepsilon_n)-V_{xc}\vert n\rangle .
\tag{EF 1}
$$

$n$ runs over bands and k points, and $p_n$ is positive for an electron and negative for a hole. $E^{GW}_n$ is the
one-shot GW energy, with $\Sigma_c$ read at the DFT energy and without the factor $Z$.

**An exciton.** Let $A_{cv}$ be the amplitude of an electron in band $c$ and a hole in band $v$ of the same k, with
$\sum_{cv}\vert A_{cv}\vert^2=1$. The exciton $\mathcal S$ has the weights and the energy

$$
p_c=\sum_v\vert A_{cv}\vert^2,\qquad p_v=-\sum_c\vert A_{cv}\vert^2,\qquad
\Omega_{\mathcal S}=\sum_np_n\,E^{GW}_n+\langle\mathcal S\vert K_{eh}\vert\mathcal S\rangle ,
\tag{EF 2}
$$

with $K_{eh}$ the interaction of electron and hole. $J$ is the energy of the exciton without it, and
[section 5](#kernel) adds it. The amplitudes and the weights need no derivative. The exciton is an eigenstate of the BSE
Hamiltonian, and a change of its amplitudes enters $\Omega_{\mathcal S}$ only in second order.

**A mixture.** Light of some width in energy makes many excitons at once. If $\mathcal S$ appears with the
probability $P_{\mathcal S}$, the weights are the average $p=\sum_{\mathcal S}P_{\mathcal S}\,p^{\mathcal S}$. $J$ is linear in $p$, so one backward pass
serves one exciton or thousands of them, as long as their density is low and they do not interact with each other.

**Only the diagonal enters $J$.** One-shot GW keeps the DFT bands and gives each of them its own energy. So a
coherence between two bands multiplies nothing in $J$. Degenerate bands get equal weights, because only the
slope of their sum is defined. The run warns if the file treats them differently. The coherences of an exciton
come back with the kernel, (EF 8).

## 2 The internal line of $\Sigma_c$ {#rule}

Let $\omega$ be an excitation energy of the screening. An internal electron at the distance
$X=\varepsilon_a-\varepsilon_n$ from the carrier brings $-1/(X+\omega)$ into $\Sigma_c$, an internal hole at
$X=\varepsilon_n-\varepsilon_a$ brings $+1/(X+\omega)$. For carriers at the band edges $X+\omega$ is positive. It
passes through zero for a carrier deeper in its band than the lowest $\omega$, the gap: that carrier can emit an
excitation. One rule covers all carriers (`CarrierRule`),

$$
{\rm Re}\,\frac1{X+\omega+i\eta}\simeq\sum_lg_l(X)\sum_sc_{ls}\,r_s(\omega),\qquad
r(\omega)=\frac{2\omega}{\omega^2-z^2} .
\tag{EF 3}
$$

with $\eta$ a broadening. $g_l$ is a decaying exponential $e^{-\tau_lX}$, or the real or imaginary part of $e^{it_lX}$ with a
complex time $t_l$. An excitation $\omega$ enters $S(z)$, the $v-W(z)$ between the fields, with the factor $r(\omega)$. Each
$r_s$ is $r$ at one $z$, or its real or imaginary part there. So it stands for one sample $S_s$ of the screening, and the
poles of $W$ are never needed.

* **Samples.** The imaginary frequencies of [the RPA energy](rpa-forces.md#quadrature) serve all carriers down to
  $0.75\,E_{\rm gap}$ inside their band, with $\eta=0$. For a carrier inside its band the smallest $X+\omega$ is not the gap but the gap
  minus its depth, and $1/(X+\omega)$ is no sum over frequencies that all lie above it. So the frequencies then start at half of this
  smallest distance (`quadrature.response_rule`). For a carrier 0.44 eV deep at a gap of 1.23 eV, 14 frequencies that start there have an error of
  0.02 %, and 0.2 % if they start at the distance itself. If one carrier lies deeper than $0.75\,E_{\rm gap}$, the code also takes
  the real and the imaginary part of $S$ at a few points $z_j=a_j+1.5\,i\eta$ next to the real axis. Then $\eta$ is
  `sigma_regularization_ev`, for every pair of all carriers.
* **Points.** Seen from $y$, at the height $\eta$ over the real axis, the best sum over these samples misses a pole by
  the factor $\prod_j\vert(y-z_j)/(y-\bar z_j)\vert$. Each new point goes where this is largest, until it is
  below 0.1 % for every carrier deeper than $0.75\,E_{\rm gap}$, also for one that stays clear of the poles.
* **Windows.** Only an internal state that lies closer to the band edge than the carrier can cross. If electrons lie
  deep, the internal electrons up to 0.15 Ry above the highest of them get a window of their own with complex
  times. For deep holes the internal holes get one. All other states share a window that needs the
  imaginary frequencies only.
* **Weights and multi-scale spacing.** One least-squares fit per window gives the $c_{ls}$, with the same relative error
  next to a pole as far from it (refusing a singular basis with `GATE carrier_rule`). In definite pole-free windows
  ($\text{low}\ge2\eta$, not close to a pole), `quadrature._box_times` sets the minimax decay tolerance relative to the
  dynamic range $r=\text{high}/\text{low}$ as $\max[10^{-12}, \min(10^{-6}, 10^{-4}/r)]$, keeping uniform relative accuracy across
  multi-decade denominator spans. On unbroadened ($\eta=0$) windows, `quadrature._distances` anchors its first logarithmic
  step to the smallest denominator `scale = max(x_min + lowest, 1e-6)` via
  $\max(10^{-12}\,\mathrm{span}, \min(10^{-3}\,\mathrm{span}, 0.05\,\mathrm{scale}))$, keeping the collocation grid dense
  where $X+\omega$ is smallest across both narrow- and wide-gap insulators. In a window near a pole the excitation energies of the
  grid have steps of $\eta/8$, and below $\eta$ as many points per factor $e$ (`quadrature._low_excitations`): a lowest
  excitation far below $\eta$ would lie inside the first step, and the fit was then wrong between its two lowest points
  (refused with 10 % at a gap of 0.04 eV). The forces need the slope of the fitted function
  in $X$, and next to a pole the slope is about $\ln(1/{\rm error})$ times less accurate than the value. So a rule that
  gives $\Sigma_c$ to 0.1 meV can still miss its slope by 10 %. The fit is damped, because large weights of opposite sign
  would amplify the errors of the samples. They are still several times larger than for shallow carriers. So with a deep
  carrier the times of $\chi^0$ at the imaginary frequencies are taken for a smaller error (`quadrature._DEEP_TIME_ERROR`).
* **Check.** The error of the rule is measured at the points of the fit and halfway between them, relative to $1/\vert X+\omega+i\eta\vert$, and
  the run stops above 5 %. In about 200 trial cases with gaps from 0.03 to 9 eV and carriers 5 eV deep or more it was 4 % at most, for
  carriers just short of $0.75\,E_{\rm gap}$, which use the imaginary frequencies only, and mostly below 1 %.

At the $z_j$ the response has the form (RF 6) with complex times, so $e^{it(\varepsilon_a-\varepsilon_i)}$ still separates.

## 3 Screening and Green's function {#line}

The rule turns the $\Sigma_c$ part of $J$ into the traces of (RF 8),

$$
J_c=\frac1{N_k}\sum_{q,s}{\rm Tr}[S_sL_s],\qquad
L_s=\sum_{n,a}\mp\,p_n\Bigl[\sum_lc_{ls}\,g_l(X)\Bigr]\,b_{an}^\dagger b_{an} ,
\tag{EF 4}
$$

with the upper sign for internal electrons. The [omitted bands](rpa-forces.md#functional) are internal electrons far
from any pole. They add $-(2w_\nu/\Delta)\,\mathcal F$ to the $L_s$ of the imaginary frequencies, $\mathcal F$ now with the measure of the
carriers, so $C=-(2w_\nu/\Delta)\,S$ in (RF 11).

$K$ and the carriers share one $t$ per frequency. It is the best one for the moments of the occupied states plus $s$ times those of the
carriers, that is for the states that are occupied while the carriers are there: $s=1$ for an exciton in a large cell at $\Gamma$,
$1/N_k$ for one pair of Bloch states (`energies._carriers_in_trial`). For each of the two sets $\mathcal F$ is then below its best value by
a term of second order in the difference to that set's own $t$. The occupied states alone are not enough. An electron in an empty cage lies
where they have no weight, so their $t$ is arbitrary there. In a cell of 368 atoms the omitted bands raised such an electron by 0.43 eV
with it. With its own $t$ they lower it by 0.28 eV, and that is what the GW run finds. The forces on the four Na atoms around it changed by up to
0.18 eV/Å. The force is the slope of (RF 11) at fixed $t$, so it is off by a term of first order in what $t$ misses, the energy by one of second order.
What is left of that is small: with 30 times the electron's weight in the moments, so nearly its own $t$, no force on it changes by more than
0.009 eV/Å in that cell, and by 0.005 eV/Å in one of 184 atoms with the pair side by side. A path is too coarse a test: over six geometries on the way of
such an electron the BSE energies fall by 3.51 eV, and the work of the forces is 3.57 eV with the new $t$ and 3.44 eV with the old one, with up to 5 % in
single parts for either.

Backwards, $dJ_c$ has two parts. In ${\rm Tr}[\bar K_s\,dK_s]$ the outer states are the occupied ones, as in the RPA
energy. In ${\rm Tr}[S_s\,dL_s]$ they are the carriers, and $\Sigma_x$ joins them as one more term. With `rpa_forces` and
`gw_density_file` in one run the two energies come one after the other, each with its own $t$. With the carriers in the $t$ of the RPA energy $E_c$
would no longer be at its best value, and its force would miss a term of first order: for an exciton in a cell of 184 atoms they are off by 17 meV and
by up to 0.012 eV/Å, on the two sulfur atoms.

**Next to the real axis** $K=K_R+iK_I$ and $S=S_R+iS_I$ with four Hermitian matrices. With $L_R$ and $L_I$ the sums
that stand with $S_R$ and $S_I$,

$$
{\rm Re\,Tr}\bigl[(1+K)^{-1}(L_R-iL_I)(1+K)^{-1}dK\bigr]+{\rm Tr}[S_R\,dL_R]+{\rm Tr}[S_I\,dL_I]
\tag{EF 5}
$$

takes the place of the two traces in (RF 8). The numbers $2x/(x^2-z^2)$ in $K$ have phases between 0 and some
$2\alpha<\pi$. So $e^{-i\alpha}(1+K)$ has a positive Hermitian part, and Cholesky factorizations invert it. The omitted
bands lie far above $\vert z\vert$ and answer as at $z=0$.

## 4 The carriers follow the atoms {#following}

Let $\vert Q_n\rangle$ be $p_n\,[\Sigma_x+\Sigma_c(\varepsilon_n)-V_{xc}]\,\vert n\rangle$, from stored and omitted bands. When the state moves
by $\vert dn\rangle$, $J$ changes by $2\,{\rm Re}\,\langle dn\vert Q_n\rangle$. First-order perturbation theory for $\vert dn\rangle$ turns this into $dH$:

| a carrier mixes with | contribution to $\vert\chi_n\rangle$ in (RF 4) |
|---|---|
| the other bands of the set, from the lowest to the highest band with a weight | $\tfrac12\sum_m\Theta_{mn}\vert m\rangle$ of (RF 17) |
| the other stored bands | $\sum_m\vert m\rangle\langle m\vert Q_n\rangle/(\varepsilon_n-\varepsilon_m)$, one by one |
| the omitted bands | $\vert y_n\rangle$ of one linear solve, $(H-\varepsilon_n)\vert y_n\rangle=-P\,\vert Q_n\rangle$ |

$P$ projects on the omitted bands. The DFT energy adds $\tfrac12p_n\vert n\rangle$, because $d\varepsilon_n=\langle n\vert dH\vert n\rangle$. The energy at
which $\Sigma_c$ is read moves too: that is the diagonal of $\Theta$.

**The cell around Γ.** With `head_correction = full` a carrier also has the terms with $q+G=0$. Each state meets only
itself there, so the frequency integral is exact, with $\epsilon$ of [(RF 20)](rpa-forces.md#head) at $\nu=0$:

$$
E^\Gamma_{\rm electron}=\frac1{2N_k\Omega}\Bigl\langle v(q)\Bigl[\frac1{\epsilon(q,0)}-1\Bigr]\Bigr\rangle_\Gamma,\qquad
E^\Gamma_{\rm occupied}=-E^\Gamma_{\rm electron}-\frac{\langle v(q)\rangle_\Gamma}{N_k\Omega}.
\tag{EF 9}
$$

All electrons and all holes get the same slope from it. An electron and a hole without their attraction get it twice, an
exciton not at all ([section 5](#kernel)). It matters most in a sheet, where screening is weak:

| cell, k points | head in the gap | its slope, part of that of the gap | error of the force pass |
|---|---|---|---|
| Si, $2\times2\times2$ | 0.10 eV | 1.0 % | 0.3 % |
| hBN sheet, $3\times3$ | 2.51 eV | 19 % | 0.1 % |

The reference is the difference of LorraX's `eqp0.dat` with `head_correction` on and off at displaced atoms. In a crystal the
head and its slope fall as $N_k^{-1/3}$. In a sheet $v(q)q^2\propto q$. The gap still falls as $N_k^{-1/2}$, because of
$\langle v\rangle$ in the second part of (EF 9), but that does not depend on the atoms. The slope falls as $N_k^{-1}$ once the
mesh is finer than the inverse screening length, and more slowly before (about $N_k^{-0.4}$ between $3\times3$ and $12\times12$ in hBN).

## 5 Exchange and attraction {#kernel}

In the Tamm–Dancoff BSE with the static $W(0)$, the interaction of electron and hole adds two terms to (EF 1),

$$
\Omega=J+\frac{w_x}{N_k}\,\rho^\dagger V\rho-\sum_{R\mu\nu}W_R(\mu,\nu)\,D_R(\mu,\nu),
\tag{EF 6}
$$

$$
\rho_\mu=\sum_{cvk}\psi_{ck}(r_\mu)\,A_{cvk}\,\psi^*_{vk}(r_\mu),\qquad
D_R(\mu,\nu)=\Bigl\vert\frac1{N_k}\sum_{cvk}e^{ikR}\,\psi_{ck}(r_\mu)\,A_{cvk}\,\psi^*_{vk}(r_\nu)\Bigr\vert^2 ,
$$

with $w_x=2$ for the singlet, 1 for spinors, and $W_R=\sum_qe^{iqR}W_q(0)$. $D$ is the *pair distribution*: the electron at the point $r_\mu$,
the hole at $r_\nu$, and $R$ between their cells. A mixture has the average of $\rho^\dagger V\rho$ and of $D$. Bands, orbitals
and $W$ follow the atoms,

$$
d\Omega=\sum_np_n\,dE^{GW}_n+2\,{\rm Re}\sum_n\langle d\psi_n\vert\kappa_n\rangle
-\sum_q{\rm Tr}\bigl[D_q^{T}\,dW_q(0)\bigr].
\tag{EF 7}
$$

$A$, its density matrix, the energies of the bands and $D$ are the file `exciton_gradient.h5` (written and read by `bse.bse_gradient`). The BSE hands
them to the GW run and not the other way round: $D$ is one matrix per $R$, while the change of $W$ would be one per atom and direction.
So the kernel needs no screening and no backward pass of its own. What it costs in addition is one product with all fields per exciton with a weight, for the
orbitals (`StoredBands.act`, as large as exact exchange for the bands of the window), and two at $\Gamma$ with real orbitals if $A$ is complex. In CO (1500 points,
60 bands, four excitons, one GPU) these take 0.9 of 26 s, compilation included; with many excitons or k points they can count.

* **$W(0)$.** With $W=h\,(1+K)^{-1}h^\dagger$ the last term is ${\rm Tr}[(1+K)^{-1}L\,(1+K)^{-1}dK]/N_k$ with
  $L=N_k\,h^\dagger D_q^{T}h$ (`gw.forces.kernel.Kernel.line` transforms $D_R\to D_q$ via distributed local k-FFT) and $K$
  at $\nu=0$. That is one more sample beside those of section 3. Its $\bar K$ joins theirs before the pass through the
  occupied states.
* **Orbitals.** With the partners $\vert P_c\rangle=\sum_vA^*_{cv}\vert v\rangle$ of an electron and $\vert P_v\rangle=\sum_cA_{cv}\vert c\rangle$ of a hole,

$$
\kappa_n(r)=\frac{w_x}{N_k}\,U(r)\,P_n(r)-\sum_\nu W(r,r_\nu)\Bigl[\sum_a\psi_a(r)\,P^*_a(r_\nu)\Bigr]P_n(r_\nu),
\tag{EF 7a}
$$

  where $a$ runs over the states of the kind of $n$, electrons or holes, and $U$ is the potential of $\sum_c\psi_cP_c^*$, for a hole its conjugate. With several k points the
  second term is a sum over $q$. It has the form of $\Sigma_x\vert n\rangle$, with $W(0)$ for $v$ and the partners at the interpolation points, and the same routine makes it
  (`gw.forces.kernel.Kernel.opened`). At $\Gamma$ with real orbitals the real and the imaginary part of $A$ count as two excitons, and everything is real.
  $\kappa_n$ joins the $\vert Q_n\rangle$ of section 4. The carriers are now all bands of the BSE window.
* **Mixing among the electrons, or among the holes.** Here the kernel has a simple form, because $A$ solves the BSE:

$$
\frac{\langle c\vert\kappa_{c'}\rangle-\langle c'\vert\kappa_c\rangle^*}{\varepsilon_{c'}-\varepsilon_c}
=P_{cc'}\,\frac{E^{GW}_{c'}-E^{GW}_c}{\varepsilon_{c'}-\varepsilon_c},\qquad P_{cc'}(k)=\sum_{v}A_{cvk}A^*_{c'vk}
\tag{EF 8}
$$

multiplies $\langle c'\vert dH\vert c\rangle$. So the coherences between bands act through the DFT Hamiltonian, scaled by the ratio of
the distances in GW and in DFT. [Del Grande and Strubbe](https://arxiv.org/abs/2502.05144) use this form. They leave out the change of $W$ and the mixing with
all bands outside the window, which (EF 7) contains. The force pass takes the right-hand side, which has no small denominators. For degenerate bands the ratio counts as one.

**Two checks** stop a file from another run. $\sum_n\langle n\vert\kappa_n\rangle$ over the electrons, and over the holes, must be exchange plus attraction of the BSE run to 5 % of their
sizes (`GATE exciton_gradient_orbitals`): the two differ by the error of the interpolation, and by much more if the amplitudes belong to orbitals with other phases. The attraction with the $W(0)$ of the
force pass must be that of the BSE run (`GATE exciton_gradient_screening`).

**The changed orbital stays on the FFT grid**, here as in the [ground state](rpa-forces.md). The interpolation vectors are fitted to products of unchanged orbitals. The slope in
$\psi_n(r_\mu)$ alone would keep these vectors fixed. In CO that leaves out 3 to 4 % of the force of an exciton, whether there are 1500 or 4500 points, and the forces no longer sum to zero ([below](#accuracy)).

**Terms with $q+G=0$.** For a neutral pair the heads cancel, because $\Sigma$ is read at the DFT energies and without $Z$: the head of $W(0)$ widens the GW gap by the energy
that it adds to the attraction. That is 99 meV in silicon on a $2\times2\times2$ grid, 2.5 eV in the hBN sheet on a $3\times3$ grid and 0.73 eV in an MoS₂ sheet of 108 atoms at Γ, and the
exciton energies of the BSE run are the same to $2\cdot10^{-5}$ eV with `head_correction` on and off. So the force pass leaves
the heads out for an exciton, value and slope.

**Degenerate excitons**, for example those of two valleys, have one defined slope, that of their sum. Give them equal weights;
the BSE run refuses otherwise (`GATE exciton_weights_degeneracy`).

## 6 Excitons between quasiparticle states {#active}

Sections 1 to 5 give every band its own GW energy. A one-shot GW run also writes the whole matrix $H^{QP}_{ij}$ between the bands of its $\Sigma$ window, and the BSE with
`qp_rotations_file` takes its eigenstates $\vert n'\rangle=\sum_iU_{in'}\vert i\rangle$. Then an orbital of the DFT run with a wrong shape is put right by the mixing, and the result
depends much less on the DFT start. The energy of the exciton is

$$
\Omega={\rm Tr}[\rho\,H^{QP}]+\langle\mathcal S\vert K_{eh}\vert\mathcal S\rangle,\qquad
\rho=\sum_{m'n'}\vert m'\rangle P_{m'n'}\langle n'\vert=\sum_ap_a\vert a\rangle\langle a\vert ,
\tag{EF 10}
$$

with the whole matrix $P$ of (EF 8), electrons positive and holes negative. Few of its eigenstates $\vert a\rangle$ have a weight.

**What follows the atoms.** $\Omega$ depends on the orbitals through the space of the bands of the window, because $H^{QP}$ is diagonalized in it, and on the operators.

* A rotation of the bands inside the window changes nothing. Inside the exciton's own electrons, or holes, the amplitude $A$ is stationary. So the derivative of the
  rotation is never needed.
* Bands of the window mix with bands outside: $\vert di\rangle=\sum_{m\ {\rm outside}}\vert m\rangle\langle m\vert dH\vert i\rangle/(\varepsilon_i-\varepsilon_m)$, stored and omitted ones as in
  [section 4](#following).
* $H^{QP}$ changes as an operator: the states $\vert a\rangle$ with the weights $p_a$ take the place of the carriers of section 1, and $\Sigma_c$ is read at
  $\langle a\vert H\vert a\rangle$. Deeper than
  $0.7\,E_{\rm gap}$ inside the bands it is a straight line in that energy, because up to there the imaginary frequencies of [section 2](#rule) are enough.
* Exchange and attraction mix $n'$ with quasiparticle states that the exciton does not contain, further up or across the gap. That is first order in
  $\langle m'\vert\kappa_{n'}\rangle/(E_{n'}-E_{m'})$, and $dH^{QP}$ is taken as $dH$ there.

**Approximations.** The omitted bands see only the diagonal of $\rho$ between bands. LorraX's matrix is $\frac12[\Sigma_{ij}(\varepsilon_i)+\Sigma_{ij}(\varepsilon_j)]$, not $\Sigma$ at
$\langle a\vert H\vert a\rangle$. Both make the energy of the force pass differ a little from that of the BSE run; rank 0 prints the two.

**Test.** 46 atoms with an S₂ pair and an empty chlorine site (hackmanite), 2×2×1 k points, along the path on which a sodium ion follows the electron from S₂ into the empty site. The DFT start holds the
gap open with a potential in the empty site (`energy_pseudo_dir`). The reference is the energy of the same excitons in two GW and BSE runs 0.23 Å apart:

| place on the path, gap of the start | excitons | energy difference | force |
|---|---|---|---|
| beginning, 2.4 eV | sum of the four lowest, S₂ and charge transfer, which cross there | 0.615 eV/Å | 0.608, 1.2 % less |
| a quarter | mean of the eight lowest, charge transfer | 1.416 | 1.471, 3.8 % more |
| end, 0.5 eV | the two lowest at 300 K | 1.470 | 1.572, 7.0 % more |

Single excitons that cross within the step have no such reference; compare sums over them.

**Filled and empty states apart.** The BSE excites the determinant of the filled DFT bands, and the RPA gives the energy of the same determinant. $H^{QP}$ also has elements
$V_{ai}=\langle a\vert H^{QP}\vert i\rangle$ between empty and filled bands. Diagonalizing the whole matrix turns filled bands into empty ones by $V_{ai}/(E_a-E_i)$, which is nothing at a gap of
several eV and too much next to a crossing of two localized levels, where an electron is transferred. `python -m bse.qp_apart` diagonalizes the filled and the empty block alone and keeps $V$ for the
forces. The two spaces then follow the DFT orbitals. With $\vert di\rangle=\sum_a\vert a\rangle\langle a\vert dH\vert i\rangle/(\varepsilon_i-\varepsilon_a)$,

$$
d\Omega\big\vert_{\rm spaces}=2\,{\rm Re}\sum_{ai}\frac{\langle i\vert dH\vert a\rangle}{\varepsilon_i-\varepsilon_a}\Big[(V\rho-\rho V)_{ai}+\langle a\vert\kappa_i\rangle-\langle i\vert\kappa_a\rangle^*\Big],
\tag{EF 11}
$$

with $\langle a\vert\kappa_i\rangle$ the slope of exchange and attraction, turned from the quasiparticle states to the bands. It takes the place of the mixing across the gap in the list above.

Hackmanite, 184 atoms, electron moved: the levels of S₂ and of the empty site are 0.09 eV apart in GW and couple by 0.03 eV. The whole matrix mixed them by 5 %; it put the second exciton 0.6 eV
too high and gave every atom 2.3 times the force of ΔSCF. At a gap of 3.7 eV the lowest excitons differ by 9 meV. With the spaces apart the force along the path of the sodium ion is 3.07 eV/Å, the slope of the exciton
energies 3.10. ΔSCF gives 2.10: near that end PBE has the filled level 0.02 eV below its conduction band, and one-shot GW inherits the orbitals. At 60 % of the path the two methods differ by 11 %, with a correlation of 0.998 over all atoms.

**The DFT start.** One-shot GW keeps the density and the orbitals of the DFT run, and with them the slopes. The same cell from a start without any potential, $\mathrm{S}_2^{2-}$
[filled by hand](../how-to/forces.md#no-gap) and self-consistent: the exciton forces change by 20 % rms, their part along the path by 10 % at the beginning and 5 % at the end, the stretch of S–S at the end by 24 %. The
lowest exciton is 0.2 to 0.3 eV lower at both ends. This is larger than the error of the derivative, so quote it with the forces.

## 7 What is missing {#missing}

* **Coherences between excitons.** A mixture has probabilities only. During a light pulse, $\langle\mathcal S\vert dH_{\rm BSE}\vert\mathcal S'\rangle$ would add
  terms that oscillate with $\Omega_{\mathcal S}-\Omega_{\mathcal S'}$.
* **The full BSE** (`full_bse`), a pair momentum $Q\ne0$, and a finer k grid for the BSE (`kgrid_fine`).
* **The ground state.** The file holds only what the excitation adds to its forces.

## 8 Accuracy {#accuracy}

Cells with displaced atoms, against the derivative of the same energy by finite differences.

**Excitons.** The reference is the exciton energy of whole GW and BSE runs, each on its own DFT ground state, with the atoms
moved by $\pm0.0025$ bohr along x, y and z. "Kernel" is the reference and the force without the GW energies of the bands:

| cell | exciton | force | kernel, eV/bohr | its error |
|---|---|---|---|---|
| Si, attraction 0.2 to 0.3 eV | lowest | 0.3 % | 0.34 | 3 % |
| Si | second | 0.3 % | 0.24 | 3 % |
| Si | third | 0.6 % | 0.22 | 4 % |
| Si | mixture of the six lowest | 0.7 % | 0.05 | 7 % |
| hBN sheet, attraction 3.0 eV | lowest | 1.0 % | 0.02 | 9 % |
| hBN sheet | mixture of the two lowest | 1.0 % | 0.06 | 5 % |
| hBN sheet, attraction 1.8 eV | third | 0.2 % | 0.15 | 11 % |

These differences are good to about 10 meV/bohr only. The full-frequency $\Sigma_c$ of a GW run is off by 1 to 2 meV, by an amount that changes by hundredths of a meV with the
geometry, and the step is 0.005 bohr. That was measured in the MoS₂ sheet with spin–orbit coupling, for an electron and a hole at K, against $\Sigma$ with every
plane-wave state and no interpolation (meV/bohr):

| displaced | $\Sigma_x$: exact, force | $\Sigma_c$: exact, force | $\Sigma_c$ from differences of GW runs |
|---|---|---|---|
| Mo along x | 20.2, 20.0 | −9.9, −9.9 | −18 to −20 |
| S along y | 43.5, 43.5 | −19.6, −19.6 | −34 to −36 |
| S along z | 493.3, 493.1 | 467.2, 468.8 | 458 to 460 |

With the exact slopes of the bands in the differences, the force of the lowest exciton of this sheet is right to 1.2 of 376 meV/bohr; with those of the
GW runs it seems to be 10 to 16 off.

Exchange and attraction make 6 to 11 % of the force in silicon and 2 to 7 % in hBN with its 15 times
stronger attraction. Nearly all of this comes from the change of the orbitals: the change of $W(0)$ contributes 0.3 to 1.7 % in silicon. In hBN it is
6 % for the lowest exciton and has the other sign for the second one, 6 meV higher, so that 1.6 % are left in their average; for the third it is 0.4 %. DFT slopes in place of the GW slopes of the bands cost 1 to 2 % in silicon, but 26 % for the two lowest excitons of hBN and 10 % for the third. Larger steps mislead: at $\pm0.01$ bohr neighbouring excitons mix, and the reference for
the third one in silicon is itself 44 % off.

**A molecule.** CO along a general direction in a box of 10 bohr, 50 Ry, the mean of the four lowest singlets at 9.2 eV. The energies of three GW and BSE runs, with bond lengths 0.02 bohr apart, give a
force of 9.36 eV/Å along the bond, 1.62 of it from the kernel:

| stored bands up to | interpolation points | force along the bond | sum of the forces on C and O, eV/Å |
|---|---|---|---|
| 35 eV (60 bands) | 1500 | 0.3 % too large | 0.05 |
| 62 eV (150 bands) | 1500 | 0.4 % too small | 0.06 |
| 62 eV (150 bands) | 3000 | 0.5 % too small | 0.05 |

A hole in the highest filled orbital and an electron in the two lowest empty ones, without kernel: 6.62 eV/Å, and 6.63 from the differences of the GW energies.
Every part of the four singlets is known from differences as well: bands 7.75 eV/Å, their mixing 2.60, orbitals in the kernel −0.96 and $W(0)$ −0.02.

**Conservation of energy.** The same molecule with its bond along a face diagonal, where excitons of different symmetry cross without mixing. It starts at rest at 1.140 Å, close to the equilibrium of the ground state, in the lowest bright singlet
($5\sigma\to2\pi^*$, 8.97 eV), and follows $E_{\rm RPA}+\Omega$ by velocity Verlet in steps of 0.5 fs. Every step has a DFT, a GW and a BSE run of its own; the exciton is the one most like that of the step before (overlap squared 0.9985 or more),
the first of the spectrum at the start and the fourth from 1.35 Å on. The bond goes out to 1.512 Å in 15 fs and back to 1.345 Å in 23 fs, with up to 0.59 eV of kinetic energy. Largest changes of the total energy, and of its
parts against the work of their own forces, in meV:

| stored bands up to | total energy | time step | $E_x-E_{xc}$ | $E_c$ | exciton |
|---|---|---|---|---|---|
| 62 eV (150 bands) | 9.0 | 3.2 | 2.9 | 4.0 | 8.9 |
| 35 eV (60 bands) | 6.1 | 3.2 | 2.1 | 8.3 | 13.7 |

The change belongs to the bond length more than to the time: at the same length it is the same on the way out and back to 1 to 4 meV. The part of the exciton is 0.3 to 0.4 % of the work of its force, 3.3 eV on the way out. With 60 bands $E_c$ has the
opposite sign and takes half of it away. The forces of the exciton on C and O, 8 to 9.8 eV/Å, balance to 0.09 eV/Å at every step, also where band 2, with 6 % of the hole, comes to lie deeper than $0.75\,E_{\rm gap}$. One of the steps with 60 bands,
at 1.37 Å, was made with 61, because bands 60 and 61 cross there within 1 meV.

**Weights alone.** All 23 states of the displaced silicon cell within 3.2 eV of the band edges, 17 holes and 6 electrons, one at a time against exact slopes
with all bands and no interpolation:

| states | median | rms error, of the rms force | largest |
|---|---|---|---|
| all 23 | 0.41 % | 7.6 of 1643 meV/bohr | 1.3 % |
| the 10 deeper than 2.5 eV | 0.86 % | 9 of 1225 meV/bohr | 1.3 % |
| a hole 3.1 and an electron 2.5 eV deep together | 0.9 % | | |

In the hBN sheet, holes 2.6, 3.7 and 5.3 eV below the valence edge are 0.3, 0.1 and 2.0 % off; the last one has a force of 102 meV/bohr only.

States deeper than $0.75\,E_{\rm gap}$ use the points next to the real axis. Without the [mixing of the empty bands with the omitted ones](rpa-forces.md#border)
the largest error is 3.8 % and the rms error 13 meV/bohr. A 16-atom GaAs cell with two holes 3 eV deep and an electron, folded from the 2-atom one and with
its atoms in another order, gives the force of the small cell on every atom to 0.04 %.

## 9 Limits {#limits}

The [limits of the backward pass](rpa-forces.md#limits), and:

| the run needs | else |
|---|---|
| weights between DFT bands, finite and nonzero, on the k grid of the WFN; `eigenvectors.h5` refuses quasiparticle-rotated amplitudes (use `exciton_gradient.h5` with `qp_rotations_file` / `bse.qp_apart` per [section 6](#active)) | `GATE gw_density_file` |
| no crystal symmetry in the WFN, and weights that are even in k | `GATE gw_density_symmetry` |
| a time rule for the deepest carrier | `GATE carrier_times`, `GATE carrier_rule` |
| no weight above the bands of $\Sigma$ (`ncond`), to whose pairs the interpolation is fitted | `GATE gw_density_window` |
| equal weights on degenerate excitons in `exciton_weights` | `GATE exciton_weights_degeneracy` |
| for the kernel, a BSE run without `full_bse`, `local_fields`, `kgrid_fine`, or shifted $k_0$, with one spin channel, time reversal, insulator occupations, real static $W(0)$, and an in-bounds QP rotation window | `GATE exciton_gradient`, `exciton_gradient_q0_head`, `_spin`, `_trs`, `_occupations`, `_complex_w`, `_qp_rotation` |
| eigenvectors good enough that the energy which is differentiated is the solver's to $10^{-5}$ Ry | `GATE exciton_gradient_energy` |

* The smallest weights are left out, as many as together make 0.2 % of the electrons, or of the holes. The others
  grow to keep the sum (`gw.forces.without_small`). One of them deeper than $0.75\,E_{\rm gap}$ brings the
  broadening $\eta$ to every pair, also to carriers at the band edges.
* A deep carrier can sit on a strong excitation of $W$. A sign is a $\Sigma_c$ that moves by 50 meV when `sigma_regularization_ev` is doubled. Its energy and its
  force then depend on the broadening.
* Carriers should lie in the lower half of the way to the first omitted band. The run warns otherwise.
* The stored bands are the lowest `number_bands_chi`, in $\Sigma_c$ as in $W$. `number_bands_sigma` does not enter the forces.
