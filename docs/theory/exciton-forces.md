# Forces of excited electrons and holes {#exciton-forces}

`gw_density_file` writes minus the gradient of the GW energies of chosen bands, each with a weight: of a single
carrier, of one exciton, or of the mixture that light makes. This page says what the weights mean, how the
code treats a carrier that can emit an excitation, and what is missing. The backward pass, the symbols and the
equations (RF n) are those of [Forces from one backward pass](rpa-forces.md).

Code: `gw.forces.quadrature` (the rule of section 2), `gw.forces.matrices.near_axis_stage` (section 3) and
`gw.forces.energies.carrier_energy`. From deck to file: [how-to](../how-to/forces.md#excited).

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

with $K_{eh}$ the interaction of electron and hole. So $J$ is the energy of the exciton without that interaction. The
weights need no derivative. The exciton is an eigenstate of the BSE Hamiltonian, and a change of its amplitudes
enters $\Omega_{\mathcal S}$ only in second order.

**A mixture.** Light of some width in energy makes many excitons at once. If $\mathcal S$ appears with the
probability $P_{\mathcal S}$, the weights are the average $p=\sum_{\mathcal S}P_{\mathcal S}\,p^{\mathcal S}$. $J$ is linear in $p$, so one backward pass
serves one exciton or thousands of them.

**Only the diagonal enters.** One-shot GW keeps the DFT bands and gives each of them its own energy. So a
coherence between two bands multiplies nothing in $J$. Degenerate bands get equal weights, because only the
slope of their sum is defined. The run warns if the file treats them differently.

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
  $0.75\,E_{\rm gap}$ inside their band, with $\eta=0$. If one carrier lies deeper, the code also takes the real and the
  imaginary part of $S$ at a few points $z_j=a_j+1.5\,i\eta$ next to the real axis. Then $\eta$ is
  `sigma_regularization_ev`, for every pair of all carriers.
* **Points.** Seen from $y$, at the height $\eta$ over the real axis, the best sum over these samples misses a pole by
  the factor $\prod_j\vert(y-z_j)/(y-\bar z_j)\vert$. Each new point goes where this is largest, until it is below 1 %.
* **Windows.** Only an internal state that lies closer to the band edge than the carrier can cross. If electrons lie
  deep, the internal electrons up to 0.15 Ry above the highest of them get a window of their own with complex
  times. For deep holes the internal holes get one. All other states share a window that needs the
  imaginary frequencies only.
* **Weights.** One least-squares fit per window gives the $c_{ls}$. It is damped, because large weights of opposite
  sign would amplify the errors of the samples.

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
carriers, so $C=-(2w_\nu/\Delta)\,S$ in (RF 11). They take the $t$ of the occupied states, which costs an error of second
order in the difference.

Backwards, $dJ_c$ has two parts. In ${\rm Tr}[\bar K_s\,dK_s]$ the outer states are the occupied ones, as in the RPA
energy. In ${\rm Tr}[S_s\,dL_s]$ they are the carriers, and $\Sigma_x$ joins them as one more term.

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

## 5 What is missing {#missing}

* **The attraction.** The interaction $K_{eh}$ of electron and hole, and what its change does to the atoms.
* **Coherences.** Off-diagonal elements of the density matrix between bands. They act on the atoms through $K_{eh}$,
  and through a self-energy that is a full matrix between the DFT bands.
* **The ground state.** The file holds only what the carriers add to its forces.
* **Head terms.** The terms with $q+G=0$ of $\Sigma_x$ and $\Sigma_c$, head and wings.

## 6 Accuracy {#accuracy}

2-atom cells with displaced atoms, against the derivative of the same energy by finite differences:

| cell | carriers | difference |
|---|---|---|
| Si | hole 3.1 eV below the valence edge | 1.4 % |
| Si | electron 2.5 eV above the conduction edge | 1.2 % |
| Si | that hole and that electron | 1.8 % |
| hBN sheet | hole 2.6 eV below the valence edge | 0.44 % |
| hBN sheet | hole 3.7 eV below the valence edge | 1.0 % |
| hBN sheet | hole 5.3 eV below the valence edge, a small force | 3.4 % |

The carriers in silicon and the deepest hole in hBN lie so far inside the bands that they use the points next to the
real axis. The other holes in hBN do not need them, because the gap is wide. All numbers contain the [part left out at the border](rpa-forces.md#border) of
the stored bands. A 16-atom GaAs cell with two holes 3 eV deep and an electron, folded from the 2-atom one and with
its atoms in another order, gives the force of the small cell on every atom to 0.04 %.

## 7 Limits {#limits}

The [limits of the backward pass](rpa-forces.md#limits), and:

| the run needs | else |
|---|---|
| weights between DFT bands, on the k grid of the WFN. Amplitudes between quasiparticle states (`qp_rotations_file`) do not fit | `GATE gw_density_file` |
| no crystal symmetry in the WFN, and weights that are even in k | `GATE gw_density_symmetry` |
| a time rule for the deepest carrier | `GATE carrier_times` |

* The smallest weights are left out, as many as together make 0.2 % of the electrons, or of the holes. The others
  grow to keep the sum (`gw.forces.without_small`). One of them deeper than $0.75\,E_{\rm gap}$ brings the
  broadening $\eta$ to every pair, also to carriers at the band edges.
* Carriers should lie in the lower half of the way to the first omitted band. The run warns otherwise.
* The stored bands are the lowest `number_bands_chi`, in $\Sigma_c$ as in $W$. `number_bands_sigma` does not enter the forces.
