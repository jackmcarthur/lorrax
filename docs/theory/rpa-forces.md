# Forces from one backward pass {#rpa-forces}

`rpa_forces = true` writes, for all atoms, what the RPA energy at the PBE orbitals adds to the forces
of the DFT run: exact exchange in place of $E_{xc}$, and the RPA correlation energy.
`gw_density_file` writes the force of the GW Hamiltonian contracted with a density
matrix, for example the electrons and holes of an exciton. Both cost one backward pass, not one
calculation per atom and direction, and both need the closed band sums of the
[band tail](band-tail.md).

Code: `gw.forces` (deck keys, files), `gw.rpa_energy` (what is built once), `gw.rpa_algebra`
(matrices of one q), `gw.rpa_stored` (stored bands), `gw.rpa_closure` (omitted bands),
`gw.rpa_relaxation` (occupied orbitals), `gw.rpa_forces` and `gw.sigma_density` (the two
gradients), `gw.sigma_follow` (the states of $P$ move), `gw.rpa_rows` (kernels). Deck keys and refusals:
[input reference](../input_reference.md).

| symbol | meaning |
|---|---|
| $i$; $a$; $m,n$ | occupied state; any final band; external states of the density matrix |
| $P$, $\Delta$ | number of stored bands; lowest transition into a band above $P$ |
| $F_\mu$ | Coulomb-orthonormal potential of interpolation vector $\mu$ at momentum q |
| $K_q(i\nu)$ | $-v^{1/2}\chi_0v^{1/2}$ between the $F$'s, positive |
| $S$ | $1-(1+K)^{-1}$, that is $v-W$ between the $F$'s |
| $M_\kappa$ | moments $\kappa=0\ldots3$ of the bands above $P$ ([band tail](band-tail.md#moments)) |
| $H$, $V_{\rm ion}$ | Kohn-Sham Hamiltonian; its ionic part, local and nonlocal |
| $\rho^P$ | $\sum_{mn}\vert m\rangle P_{mn}\langle n\vert$ at every k, Hermitian |

## 1 The scalars

$$
E_{\rm RPA}=E_{\rm DFT}-E_{xc}+E_x+E_c,\qquad
E_c=\frac1{N_q}\sum_q\int_0^\infty\!\frac{d\nu}{2\pi}\,\bigl\{\ln\det[1+K_q(i\nu)]-{\rm Tr}\,K_q(i\nu)\bigr\},
\qquad
dE_c=-\frac1{N_q}\sum_q\int_0^\infty\!\frac{d\nu}{2\pi}\,{\rm Tr}\,[S_q\,dK_q].
\tag{RF 1}
$$

$E_x$ is the exact exchange of the occupied orbitals. The forces of $E_{\rm DFT}$ are those of the DFT run;
the file holds the rest.

The second scalar is the GW Hamiltonian against a density matrix,

$$
J=\sum_k{\rm Tr}\,\bigl[P_k\,(H-V_{xc}+\Sigma_x+\Sigma_c)\bigr],\qquad
\langle m\vert\Sigma_c\vert n\rangle=\tfrac12\bigl[\langle m\vert\Sigma_c(E_m)\vert n\rangle+\langle m\vert\Sigma_c(E_n)\vert n\rangle\bigr].
\tag{RF 2}
$$

Read in the Kohn-Sham states and energies of every geometry, $J$ is a function of the positions and its slope a
force ([below](#moving)). With the states and energies held fixed, $dJ$ is
$\sum_k{\rm Tr}[P_k\,\langle m\vert d(\ldots)/dR\vert n\rangle]$, with the matrix elements of GW perturbation theory
(`gw_density_states = fixed`). None of those elements is formed.

**One functional.** At fixed orbitals $\partial E_{\rm RPA}/\partial f_n=\langle n\vert H-V_{xc}+\Sigma_x+\Sigma_c(\varepsilon_n)\vert n\rangle$,
the GW energy of state $n$ (Kotani et al., J. Phys.: Condens. Matter 19, 365236 (2007)). So $J$ is the
first-order change of $E_{\rm RPA}$ when $P$ is added to the occupations $f$, and RPA is the ground state that
belongs to GW and BSE excitation energies: the force in an excited state is the RPA force minus
$d\Omega/dR$. With DFT forces for the ground state the two parts come from different functionals.

## 2 The backward pass {#backward}

Every change of $K$, of the internal Green's function and of the moments goes back to changes of
$H$ and of the occupied orbitals. Collected over q, frequencies and pairs, both gradients read

$$
dE=\sum_n 2\,{\rm Re}\,\langle\psi_n\vert dH\vert\chi_n\rangle
+\sum_i 2\,{\rm Re}\,\langle d\psi_i\vert R_i\rangle
+\int w\,dV_{\rm loc}+\Pi\cdot dR .
\tag{RF 3}
$$

$\chi_n$, $R_i$ (orbitals), $w$ (one function on the grid) and $\Pi$ (three numbers per atom, from the
projectors inside the closure) are the output of the pass. $d\psi_i$ and the Hartree and xc part
of $dH$ depend on each other. One linear problem removes them for all atoms at once,

$$
(H-\varepsilon_i)\,z_i+P_e\,K_{\rm Hxc}[n_z]\,\psi_i=-P_e\bigl(R_i+K_{\rm Hxc}[n_e]\,\psi_i\bigr),
\tag{RF 4}
$$

with $P_e$ the projector on empty states, $n_z=2\,{\rm Re}\sum_i\psi_i^*z_i$ and $n_e$ the density that
$\chi$ and $w$ form. It is symmetric and positive if the DFT ground state is stable: conjugate
gradients, 25 to 50 steps. Then $dE=\sum_n2\,{\rm Re}\langle\psi_n\vert dV_{\rm ion}\vert\chi_n+z_n\rangle+\int w\,dV_{\rm ion}+\Pi\cdot dR$:
the ionic potential is differentiated once.

**What the force is.** Since $\delta E_c/\delta G_0=\Sigma_c$, equation (RF 3) is $dE_c={\rm Tr}[\Delta P\,dH]$ with
$\Delta P=\int\frac{d\omega}{2\pi}\,G_0(i\omega)\Sigma_c(i\omega)G_0(i\omega)$, the first-order change of the density matrix by
correlation. An RPA force is the DFT force plus the ionic force on the charge that exchange and
correlation move, once the other electrons have relaxed around it.

**Exchange.** $E_x-E_{xc}$ needs no backward pass. It changes with the occupied orbitals and with the
core charge $n_c$ of the pseudopotentials,

$$
d(E_x-E_{xc})=\sum_i2\,{\rm Re}\,\langle d\psi_i\vert R^x_i\rangle-\int V_{xc}\,dn_c,\qquad
R^x_i=\frac2{N_k}\,(\Sigma_x-V_{xc})\,\psi_i ,
\tag{RF 4b}
$$

one more right-hand side of (RF 4). It would vanish for orbitals that make $E_x$ stationary. The
$q+G=0$ term of $\Sigma_x$ multiplies $\psi_i$ by a number and drops out of $P_eR^x_i$.

**Products of a varied orbital.** The interpolation vectors were fitted to products of stored
orbitals. $d\psi$ is none of them, so in every product one leg is the varied function on the FFT
grid and only the other one is sampled at the interpolation points. Sampling both costs 9 % of
the force in silicon.

**Atoms.** Parts are kept per atom in the order of the WFN; projector tables run by species.

### The states of $P$ move {#moving}

$J(R)=\sum P_{mn}\langle n\vert H_{\rm GW}\vert m\rangle$ in the Kohn-Sham states of the geometry $R$, with $\Sigma_c$ read at their
energies, has the slope

$$
dJ=dJ\big\vert_{\rm fixed}+\sum_n\frac{\partial J_c}{\partial\varepsilon_n}\,d\varepsilon_n
+\sum_n2\,{\rm Re}\,\langle dn\vert Q_n\rangle,\qquad
Q_n=\sum_mP_{mn}\,H_{\rm GW}\vert m\rangle .
\tag{RF 4c}
$$

$dn$ and $d\varepsilon_n$ belong to $dH$ alone. So both terms are again a matrix against $dH$,

$$
T_{mn}=\frac{\langle m\vert Q_n\rangle-\langle n\vert Q_m\rangle^*}{\varepsilon_n-\varepsilon_m},\qquad
T_{nn}=\frac{\partial J_c}{\partial\varepsilon_n},
\tag{RF 4d}
$$

between bands of the same occupation. Pairs of an occupied and an empty state are sources $R_i$ of (RF 4). What an
empty state mixes with above the stored bands is one linear solve, 8 to 10 steps. The $Q_n$ come from (RF 11) and its
counterpart for exchange. This adds about a tenth to the time of the pass.

**Forces that conserve need no self-consistency.** Energy is conserved, and the forces sum to zero, if they
are the complete slope of one function of the positions that stays the same when all atoms move together. One-shot
GW on DFT orbitals is such a function. It is not stationary in its orbitals, so their response has to be carried
along, over all bands; that is the linear response of the DFT ground state, nothing more. Self-consistency
changes which function it is, and how close it is to nature. It makes the slope harder, because
$\Sigma$ then answers to its own change. Diagonalizing $H_{\rm GW}$ in a block of bands is neither needed nor
sufficient: it gives another $P$, that of the new states between the DFT bands, and the motion of the
block is still in (RF 4c). The conserving approximations of Baym and Kadanoff answer another question,
how $G$ moves in real time. What one-shot GW does inherit is the DFT response: where the DFT gap nearly closes,
states mix with the weight 1/gap, although the GW gap may be wide.

## 3 Why the cut at band $P$ does not enter {#cut}

When an atom moves, the space of the stored bands turns into the omitted ones. A sum cut at $P$
changes with it: with that space held fixed its gradient is 40 % off (silicon, 40 bands, $\Sigma_c$).
With the closure the total is a resolvent over **all** bands,

$$
\sum_{a\le P}\frac{F\vert a\rangle\langle a\vert F}{\varepsilon_a-\varepsilon_i+z}
+\bigl[M_0\ldots M_3\ \text{of the rest}\bigr],\qquad dR(z)=-R(z)\,dH\,R(z),
\tag{RF 5}
$$

and where the cut lies drops out. What a stored band loses, the closure gains. So the stored space
is held fixed, no response of a stored empty band is needed, and no smooth cutoff. Three terms
remain: stored with stored (a rotation), omitted with omitted (the moments, at fixed trial functions,
in which they are stationary), and stored with omitted. The last one takes the same trial functions
$t_0,t_1$ for the omitted part of $F\psi_i$ and $(H-\varepsilon_i)F\psi_i$, and the same exponentials. It
is worth 0.3 % of the RPA force and up to 5 % of the $\Sigma_c$ part.

## 4 Frequencies and times

Gauss-Legendre points $\nu=c\,(1+t)/(1-t)$ with $c=\sqrt{E_{\rm gap}\cdot60\ {\rm Ry}}$; the run warns when
`force_frequencies` of them do not resolve a transition at the gap. $x/(x^2+\nu^2)$ is a sum of about 10
exponentials $e^{-x\tau}$, which separate $a$ from $i$, plus the powers $x$ and $x^3$.

**How many frequencies.** A transition $x$ puts a pole of the integrand at $t=-e^{-2i\theta}$, $\tan\theta=x/c$: next to
the end of the interval, at the distance $2x/c$. Gauss-Legendre then converges like
$\exp(-2n\sqrt{2x/c})$. The choice of $c$ makes the gap and 60 Ry equally hard, and

$$
{\rm error}\simeq12\,\exp\bigl[-2.83\,n\,(E_{\rm gap}/816\ {\rm eV})^{1/4}\bigr],\qquad
n(10^{-3})=3.3\,(816\ {\rm eV}/E_{\rm gap})^{1/4} .
\tag{RF 5b}
$$

The exponent is derived; the 12 is read off the errors the program prints for gaps of 0.07 to 4.7 eV,
which the formula meets within a factor of three over five decades. So 34 frequencies are needed at 0.07 eV,
24 at 0.3 eV, 18 at 1 eV and 12 at 5 eV: the cost grows only with the fourth root of 1/gap.

For $\Sigma_c$ an internal state at distance $X$ (empty: $\varepsilon_j-E$; occupied: $E-\varepsilon_j$) contributes
$\mp\int d\nu/\pi\;X/(X^2+\nu^2)\,S(i\nu)$, that is $1/(X+\omega)$ for an excitation $\omega$ of the screening. This is
smooth for $X>-\omega$. The weights fit $1/(X+\omega)$ itself, so states inside the bands by up to 3/4 of the
gap need no W on the real axis, no residues and no pole model. States that hold less than 0.5 % of $P$ do
not count. Deeper ones need more ([below](#deep)).

With $L(\nu)$ the internal Green's function contracted with $P$,

$$
J_c=\sum_\nu{\rm Tr}[S\,L],\qquad
dJ_c=\sum_\nu{\rm Tr}\bigl[(1+K)^{-1}L\,(1+K)^{-1}dK\bigr]+{\rm Tr}[S\,dL] .
\tag{RF 6}
$$

The first term is (RF 1) with another matrix. The second is the same kind of sum with the external
states in place of the occupied ones; its closure works with the eigenstates of $P$, electrons and
holes apart. They are not eigenstates of $H$ at one energy, and $(H-E)\phi$ is kept.

### States deeper than the gap {#deep}

A hole at depth $d$ can emit every excitation $\omega<d$: $X+\omega$ crosses zero. The imaginary axis does not hold
the answer. The best weights for 24 frequencies still miss by 60 to 80 % next to a pole. So from 3/4 of the gap
on the code does what a full-frequency GW run does, with the same broadening $\eta$
(`sigma_regularization_ev`) for every pair:

$$
{\rm Re}\,\frac1{X+\omega+i\eta}=\sum_l{\rm Re\ or\ Im}\ e^{it_lX}\,\sum_kc_{kl}\,s_k(\omega),\qquad
s(z,\omega)=\frac{2\omega}{\omega^2-z^2} .
\tag{RF 6b}
$$

* **Windows and times.** Internal states less than $d$ + 2 eV from their band edge can cross, the others cannot. Each
  window of them has one box of denominators, and LorraX's rule for that box gives the complex times $t_l$
  (`minimax.analytic_box_rule`). The box of the first ends at the last excitation that can be emitted.
* **Samples of W.** The $s_k$ belong to the imaginary frequencies and to a few points $z_j=a_j+1.5\,i\eta$ next to the real
  axis, real and imaginary part apart. At these points $\chi_0$ has the times and weights of the W model of a GW run
  (`minimax.response_group_rules`).
* **Weights.** One linear least-squares fit gives the $c_{kl}$.

**How many points.** The best sum over samples at $z_j$ misses a pole, seen from $\zeta=-X+i\eta$, by the factor

$$
\prod_j\left|\frac{\zeta-z_j}{\zeta-\bar z_j}\right|\simeq e^{-2\pi\eta/\Delta}
\tag{RF 6c}
$$

for points a distance $\Delta$ apart. Each new point goes where this product is largest, as in the compact sampling of the
W model, until it is below 1 %: 15 points for $d$ = 3 eV and 19 for 5 eV at $\eta$ = 0.25 eV. With the help of the
imaginary frequencies 11 would do at 3 eV. But then their weights amplify the error of $\chi_0$ there, some
$10^{-4}$, several thousand times. Now it is 500 times, with a damped fit.

**Why not the pole model.** A GW run samples $\chi_0$ 2.6 eV above the axis, and a model with poles fills in what is
closer. Its derivative is that of an eigenvalue problem. And an error $\delta$ of the model that is harmless in an energy
becomes $\delta/\eta$ in a slope. Here the samples carry the answer by themselves, and the derivative has the same
weights. The price is $\chi_0$ next to the axis: its times resolve $1.5\eta$ instead of 2.6 eV.

**The backward pass.** $K(z)=K_R+iK_I$ with both parts Hermitian. With $V=(1+K)^{-1}$ and $L=L_R-iL_I$, the sums that stand
with ${\rm Re}\,S$ and ${\rm Im}\,S$,

$$
dJ_c={\rm Re\,Tr}[V\,L\,V\,dK]+{\rm Tr}[S_R\,dL_R]+{\rm Tr}[S_I\,dL_I] .
\tag{RF 6d}
$$

$e^{it(\varepsilon_a-\varepsilon_i)}$ still separates $a$ from $i$. A sum with it is taken as the term and its complex conjugate, half of
each; so a complex time costs two products where a decaying exponential costs one. The bands above the
stored ones answer at the $z_j$ as at zero frequency: taking their coupling to first order in $z$ changed
the slope of a silicon hole 3.1 eV deep by less than 0.01 %.

**One state next to another.** States $n,m$ that are close mix with the weight $\langle m|dH|n\rangle/(\varepsilon_n-\varepsilon_m)$. An error of
1 meV between two states 0.05 eV apart is 20 to 50 meV/bohr in the slope of one of them. It cancels if $P$ holds both alike.

## 5 Cost

Nothing is stored for pairs (k, q), and no matrix in G, G′ appears. Per exponential the stored bands
cost products $N_\mu N_GN_{\rm band}$ and $N_\mu N_k$ transforms; the matrices of one q cost $N_\mu^3$ per
frequency. That is $N^3N_k+N^2N_k\log N_k$. Matrices $N_\mu^2$ are split over all ranks, about 100 to 130 of
them at the peak of the $\Sigma_c$ stage.

Silicon at Γ, 25 Ry, 16 frequencies, one node with 4 A100:

| atoms | points | RPA energy + forces | $H_{GW}$ gradient | whole GW run |
|---|---|---|---|---|
| 16 | 2912 | 40 s | 31 s | 61 s |
| 32 | 5824 | 66 s | 82 s | 110 s |
| 64 | 11648 | 128 s | 250 s | 510 s |

A shared preparation of 9 to 23 s comes on top, and 2.4 s for exchange with 32 atoms.

A hole 2.9 eV deep instead of a pair at the band edges, moving states, 14 points next to the real axis: 52 s instead of 28 for
16 atoms, 162 s instead of 98 for 32, with 23 GB instead of 17 on each GPU.

## 6 Checks

Two-atom cells with displaced atoms. *Exact*: every band of the plane-wave sphere, dense matrices,
central differences. The RPA rows compare at the same frequencies, relative to the length of the vector.

| system | $E_c$ | $E_x-E_{xc}$ |
|---|---|---|
| Si, 25 Ry, 2×2×2, gap 0.3 eV | 0.15 % | 0.3 % |
| GaAs with Ga 3d, 40 Ry, 2×2×2, gap 0.07 eV | 0.3 % | 0.3 % (0.8 % with half the points) |
| GaAs with Ga 3d, 80 Ry, 2×2×2, gap 0.3 eV | 0.7 % | 0.1 % |
| hBN monolayer, slab truncation, 40 Ry, 3×3×1 | 1.1 % | 0.6 % |

These are 0.1 to 1.2 meV/bohr. The net force, zero without an interpolation, is of the same size.

| system | density matrix against $H_{GW}$ | difference from exact |
|---|---|---|
| Si, Coulomb cutoff 8 Ry | band-edge pair: $\Sigma_c$ alone; all of $H_{GW}$ | 0.8 %; 0.03 % |
| Si, 8 Ry | density with off-diagonal elements, four k | 0.1 to 0.5 %; 0.07 % |
| Si, 25 Ry | band-edge pair | 0.8 to 1.9 %; 0.01 to 0.09 % |
| GaAs with Ga 3d | band-edge pair: $\Sigma_c$ alone; all of $H_{GW}$ | 2.7 %; 0.05 % |
| GaAs with Ga 3d | $\Sigma_x$; one-body part | 0.06 %; 0.06 % |

The table above holds the states of $P$ fixed, in the exact program too. With everything moving, the slope of the
one-shot GW gap between the band edges, exact values from energies in displaced cells with their own states:

| system | | fixed states | moving states | sum over the atoms, fixed | moving |
|---|---|---|---|---|---|
| Si, 8 Ry | $\Sigma_c$ | 92 % off | 0.20 % off | 0 | 0 |
| | $\Sigma_c+\Sigma_x$ | 34 % | 0.56 % | 0 | 0 |
| | whole GW energy | 18 % | 0.15 % | 0 | 0 |
| GaAs, 40 Ry | $\Sigma_c$ | 107 % | 0.21 % | 0.24 eV/bohr | 0.002 eV/bohr |
| | $\Sigma_c+\Sigma_x$ | 53 % | 0.24 % | 0.26 | 0.002 |
| | whole GW energy | 3.6 % | 0.31 % | 1.28 | 0.011 |

In silicon the energy at which $\Sigma_c$ is read corrects the whole by 0.77 eV/bohr, and the motion of the
states takes 0.09 back. In GaAs the two are 0.43 and -0.38 eV/bohr and almost cancel. The motion of the states
changes the parts by much more than the whole, because GW and DFT states are alike.
$\partial J_c/\partial\varepsilon_n$ agrees with differences to 0.1 % in silicon and 0.8 % in GaAs.

**Carriers deep in the bands** ([above](#deep)), all of the GW energy, moving states, every pair broadened by 0.25 eV in the
exact sums too. The error counts against the mean size of the slopes, which cancel in an average.

| system | states | difference from exact |
|---|---|---|
| Si, 8 Ry | hole 1.3 eV deep | 0.5 % |
| | single holes at 3.1 eV | 1.3 and 3.4 % |
| | average of two at 3.1 eV, 0.05 eV apart | 2.0 % |
| | average of all 17 down to 3.2 eV | 0.6 % |
| | electrons 1.0, 2.5 and 2.6 eV above their edge | 0.2, 0.3 and 0.5 % |
| | an electron at 2.5 eV with a hole at 3.1 eV | 0.7 % |
| GaAs, 40 Ry | single holes at 1.3 and 2.9 eV | 0.3 and 0.6 % |
| | average of all 17 down to 3.0 eV | 0.02 % |
| hBN sheet, 40 Ry | hole at 5.3 eV | 2.5 %, that is 2.5 meV/bohr |
| | average of all 8 | 1.2 % |

With the imaginary axis alone the single holes at 3 eV were off by 25 to 47 % in silicon and by 5 to 15 % in GaAs, the averages
by 2.3 and 2.6 %. In silicon the result depends on the broadening itself: 0.1 instead of 0.25 eV changes the slope of a
single hole at 3 eV by more than half, on a 2×2×2 grid with 11 to 16 crossings. One electron 2.8 eV up sits almost on a
pole of $W$: 16 % off, and 0.1 instead of 0.25 eV changes its slope by more than six times its size.

Two more traps of a reference. The frequency integral for a crossing pair with a small energy difference has a
near-pole at $\nu=\eta$: take $S(i\eta)$ out first. And degenerate states change order between displaced cells: a
pair keeps the sign of its energy difference, not of its place in the list.

By symmetry the forces in a 16-atom silicon cell vanish: 0.1 meV/bohr is left. The irreducible k
points give the forces of the full grid to $10^{-4}$ eV/Å.

**Two traps of a reference**, both predictable. A central difference is off by $\delta^2/6$ times a number of order
one, with $\delta$ the relative change of the gap over the step: in the GaAs cell 0.02 bohr changes 0.07 eV by a third, that is
2 %, and 3 % were found. And frequencies must follow the gap: 24 of them placed with $c=1$ Ry put that
reference 18 % off. (RF 5b) also explains the force errors against converged frequencies: 1.8 and 0.03 % in
silicon with 16 and 24, 3 % in the GaAs cell with 24, where the run warns.

The closure of a **single** state is less accurate than that of all occupied states together: about 1 %
of its $\Sigma_c$ gradient at 40 eV of stored bands, less with more. It holds bands outside the
plane-wave sphere too: Ga 3d at 40 Ry gains 0.28 eV of $E_c$ from them, and hardly any force.

## 7 Limits

* Scalar orbitals, full or empty bands, time reversal, PBE start, one spin channel.
* `gw_density_file` needs a WFN without crystal symmetry: symmetry partners of a q act differently
  on a single state. `rpa_forces` accepts any and averages over the space group.
* `rpa_forces.dat` leaves out the forces of the DFT run itself: add them.
* `gw_density_forces.dat` leaves out the attraction of electron and hole. What it adds, for one exciton or for
  the many that light makes: [forces of excitons made by light](exciton-forces.md).
* The energies are those of one-shot GW read at DFT energies, without the factor $Z$. Of two degenerate states only
  the common slope is defined; the run warns if $P$ treats them differently.
* One state deeper than 3/4 of the gap brings the broadening of the GW run to every pair. With 0.25 eV it changes the slope of
  the band edges by 8 % at a gap of 0.07 eV (GaAs), 1 % at 0.3 eV (silicon) and not at all at 4.7 eV (hBN).

## 8 $\Sigma_c$ between low and high states {#low-high}

At which energy does $\Sigma_c$ couple a low state to a high one? Split it by its internal state, an
electron $c$ or a hole $v$, with excitations $\Omega$ of the screening and couplings $w$, positive operators:

$$
\Sigma_c(\omega)=\Sigma^e(\omega)+\Sigma^h(\omega),\qquad
\Sigma^e=\sum_{c\,\Omega}\frac{w_{c\Omega}}{\omega-\varepsilon_c-\Omega},\qquad
\Sigma^h=\sum_{v\,\Omega}\frac{w_{v\Omega}}{\omega-\varepsilon_v+\Omega}.
\tag{RF 7}
$$

**In the ground state.** The frequency integral in $\Delta P$ (section 2) runs over products of two propagators and
leaves, per spin, for occupied $i,j$ and empty $a,b$,

$$
\Delta P_{ia}=\frac{\langle i\vert\Sigma^e(\varepsilon_i)+\Sigma^h(\varepsilon_a)\vert a\rangle}{\varepsilon_i-\varepsilon_a},\quad
\Delta P_{ij}=-\sum_{c\,\Omega}\frac{\langle i\vert w_{c\Omega}\vert j\rangle}{(\varepsilon_c+\Omega-\varepsilon_i)(\varepsilon_c+\Omega-\varepsilon_j)},\quad
\Delta P_{ab}=\sum_{v\,\Omega}\frac{\langle a\vert w_{v\Omega}\vert b\rangle}{(\varepsilon_a-\varepsilon_v+\Omega)(\varepsilon_b-\varepsilon_v+\Omega)} .
\tag{RF 8}
$$

These are the derivatives of the RPA functional by Ismail-Beigi, Phys. Rev. B 81, 195126 (2010),
regrouped. The electron part is read at the **occupied** energy, the hole part at the **empty** one.

* Every denominator is at least the gap plus the lowest excitation. There is no pole, so no broadening and
  no real axis, however deep $i$ and however high $a$. This is why RPA forces work with Ga 3d on
  the imaginary axis while the GW energy of Ga 3d does not.
* One high state weighs $1/\varepsilon_a$, two weigh $1/\varepsilon_a^2$. Hence the order found for the blocks of $dH$ in
  silicon: low-low alone misses 2 to 3 % of the RPA force, without high-high it is 0.1 to 0.7 %.
* The half-sum of QSGW, $\frac12[\Sigma_c(\varepsilon_i)+\Sigma_c(\varepsilon_a)]$, counts these two terms half and adds half of
  $\Sigma^h(\varepsilon_i)$ and of $\Sigma^e(\varepsilon_a)$, which the functional does not contain. In the last one $\varepsilon_a-\varepsilon_c-\Omega$ passes
  through zero for every $c,\Omega$ below $\varepsilon_a$, and the broadening decides the value. The SRG form is finite there
  (Marie and Loos, J. Chem. Theory Comput. 19, 3943 (2023)).

**For a quasiparticle.** Eliminating the high states from Dyson's equation at the energy of a low state $n$,

$$
E_n=\langle n\vert h+X(E_n)\vert n\rangle+\sum_a\frac{\vert\langle a\vert X(E_n)\vert n\rangle\vert^2}{E_n-\varepsilon_a},\qquad X=\Sigma_c ,
\tag{RF 9}
$$

$h$ all the rest of the Hamiltonian. Again $\Sigma_c$ is needed at the low energy, never at the high one.
Dropping it outside a low block that ends at $E_{\rm cut}$ costs at most $\Vert P_H\Sigma_c(E_n)\vert n\rangle\Vert^2/(E_{\rm cut}-E_n)$, with $P_H$ the
projector on the states above. For the valence top of silicon (Coulomb cutoff 8 Ry) the norm is 0.27 eV above
45 eV and 0.10 eV above 88 eV: 1.6 and 0.1 meV. For a block that ends at 20 eV it is below 8 meV. A small block is a controlled
approximation for energies.

**Its slope is another matter, because the block moves.** With $H=h+P_LXP_L$ and $P_L$ the projector on the
low eigenstates of $h$,

$$
dE_n=\langle n\vert dh+dX\vert n\rangle+2\,{\rm Re}\sum_a\frac{\langle n\vert dh\vert a\rangle\langle a\vert X\vert n\rangle}{E_n-\varepsilon_a}+O(X^2).
\tag{RF 10}
$$

The sum is $dP_L$; (RF 4c) contains it. It is of **first** order in the block that was dropped, while the energy
misses it only in second order. Differentiating $X$ inside the block alone leaves it out. For the valence top it is at
most 12 meV/bohr per eV/bohr of $\Vert P_H\,dh\,\vert n\rangle\Vert$ with a block of 45 eV, 36 with 20 eV: it grows as the block
shrinks. It costs one vector $P_H\Sigma_c(E_n)\vert n\rangle$ per low state and one more right-hand side of (RF 4).

**That vector** is what `gw.sigma_density.density_action` gives, for all plane waves of the orbital sphere
and without a sum over high states. With $X_l=\sum_\nu c_{\nu l}\,S(i\nu)$ of section 4 and $g_l$ the exponential of the
internal energy,

$$
\langle G\vert\Sigma_c\vert n\rangle=\sum_l e^{\pm E_n\tau_l}\sum_\mu\psi_n(r_\mu)\,
\Bigl[\sum_a g_l(\varepsilon_a)\,\psi_a(G'')\psi_a^*(r_\mu)\;*\;\sum_{\mu'}F_{\mu'}\,X_{l,\mu'\mu}\Bigr](G)
+\text{closure}.
\tag{RF 11}
$$

It is the derivative of $J_c$ with respect to the external orbital. The leg $G$ is open: it lies on the
FFT grid and was never fitted; the other one stays on the interpolation points.

**Cost against the equilibrium $\Sigma_c$ sweep**, per time point and k, products of matrices only:

| | equilibrium | open leg |
|---|---|---|
| W | poles to $N_\mu^2$ | $N_\mu^2N_G$ : potentials times $X_l$ |
| internal states | $N_\mu^2N_b$ | $N_\mu N_GN_b$ |
| external states | $N_\mu^2N_\sigma$ | $N_\mu N_GN_\sigma$ |

For 64 silicon atoms ($N_\mu=11648$, $N_G=18165$, $N_b=1086$, $N_\sigma=449$) one open point costs about 13
equilibrium points, nearly all of it in the first row. States near the gap need about 14 matrices
(exponentials and powers) on the imaginary axis, the equilibrium sweep 470 points: 0.4 sweeps, 5 % of
the whole run. With the real-axis rule at every state's own energy it would be 13 sweeps, or 1.6 runs.
The $X_l$ of different times are combinations of a few dozen matrices, so the first row need not be
paid at every point; then an open point costs about two equilibrium points (an estimate, not coded).

**Accuracy**, silicon, 40 stored bands, against every band: $\langle n\vert\Sigma_c\vert n\rangle$ of the valence top to
0.3 meV; elements to other stored bands to 6 %; the high part (norm 0.27 eV) to 12 %, 10 % where
nine tenths of it lie, 45 to 92 eV up. With the energy $E_n$ clipped to 0.2 eV inside the bands, so that no
real axis is needed, the high part is off by 13 % at the valence top, 23 to 25 % for conduction states 2 to 3 eV up,
20 % at the bottom of the valence band and 45 % at 7 eV.
