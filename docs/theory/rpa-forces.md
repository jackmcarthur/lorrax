# Forces from one backward pass {#rpa-forces}

`rpa_forces = true` writes, for all atoms, what the RPA energy at the PBE orbitals adds to the forces
of the DFT run: exact exchange in place of $E_{xc}$, and the RPA correlation energy.
`gw_density_file` writes minus the gradient of the GW Hamiltonian contracted with a density
matrix, for example the electrons and holes of an exciton. Both cost one backward pass, not one
calculation per atom and direction, and both need the closed band sums of the
[band tail](band-tail.md).

Code: `gw.forces` (deck keys, files), `gw.rpa_energy` (what is built once), `gw.rpa_algebra`
(matrices of one q), `gw.rpa_stored` (stored bands), `gw.rpa_closure` (omitted bands),
`gw.rpa_relaxation` (occupied orbitals), `gw.rpa_forces` and `gw.sigma_density` (the two
gradients), `gw.rpa_rows` (kernels). Deck keys and refusals:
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

$dJ/dR$ is $\sum_k{\rm Tr}[P_k\,\langle m\vert d(\ldots)/dR\vert n\rangle]$: the external states and
their energies stay what they are, as in the matrix elements of GW perturbation theory. None of
those elements is formed.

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

For $\Sigma_c$ an internal state at distance $X$ (empty: $\varepsilon_j-E$; occupied: $E-\varepsilon_j$) contributes
$\mp\int d\nu/\pi\;X/(X^2+\nu^2)\,S(i\nu)$, that is $1/(X+\omega)$ for an excitation $\omega$ of the screening. This is
smooth for $X>-\omega$. The weights fit $1/(X+\omega)$ itself, so states inside the bands by up to 3/4 of the
gap need no W on the real axis, no residues and no pole model. A deeper state gets the exact weight
for $\omega$ above 4/3 of its depth and a bounded one below; the run says so. This is an extrapolation:
on a 2×2×2 grid of silicon the $\Sigma_c$ part of its gradient moved by a third with the choice of
frequencies. Beyond 6 eV it is refused. States that hold less than 0.5 % of $P$ do not count.

With $L(\nu)$ the internal Green's function contracted with $P$,

$$
J_c=\sum_\nu{\rm Tr}[S\,L],\qquad
dJ_c=\sum_\nu{\rm Tr}\bigl[(1+K)^{-1}L\,(1+K)^{-1}dK\bigr]+{\rm Tr}[S\,dL] .
\tag{RF 6}
$$

The first term is (RF 1) with another matrix. The second is the same kind of sum with the external
states in place of the occupied ones; its closure works with the eigenstates of $P$, electrons and
holes apart. They are not eigenstates of $H$ at one energy, and $(H-E)\phi$ is kept.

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
| Si, 8 Ry | Γ states 1.8 eV inside the bands | 5 to 22 %; 0.3 to 1.5 % |
| GaAs with Ga 3d | band-edge pair: $\Sigma_c$ alone; all of $H_{GW}$ | 2.7 %; 0.05 % |
| GaAs with Ga 3d | $\Sigma_x$; one-body part | 0.06 %; 0.06 % |

By symmetry the forces in a 16-atom silicon cell vanish: 0.1 meV/bohr is left. The irreducible k
points give the forces of the full grid to $10^{-4}$ eV/Å.

**Two traps of a reference.** In the GaAs cell a displacement of 0.02 bohr changes the gap of 0.07 eV by
a third, and differences over it are 3 % off the slope; and 24 frequencies placed for a wide gap put
the reference itself 18 % off. Differences need steps that leave the gap alone, about 0.002 bohr there, and
frequencies that follow it (section 4).

**Frequencies.** The default of 24 is within 0.1 % of the converged silicon force and 3 % off in the GaAs
cell with 0.07 eV, where 48 are converged; the run warns in the second case. 16 cost 2 % in silicon.

The closure of a **single** state is less accurate than that of all occupied states together: about 1 %
of its $\Sigma_c$ gradient at 40 eV of stored bands, less with more. It holds bands outside the
plane-wave sphere too: Ga 3d at 40 Ry gains 0.28 eV of $E_c$ from them, and hardly any force.

## 7 Limits

* Scalar orbitals, full or empty bands, time reversal, PBE start, one spin channel.
* `gw_density_file` needs a WFN without crystal symmetry: symmetry partners of a q act differently
  on a single state. `rpa_forces` accepts any and averages over the space group.
* `rpa_forces.dat` leaves out the forces of the DFT run itself: add them.
* **Exciton forces need two more terms.** For $\Omega=\langle A\vert H_{\rm BSE}\vert A\rangle$ the density matrix gives the
  quasiparticle part. Missing are the change of the kernel, whose static $W$ enters (RF 6) as one more
  frequency $\nu=0$ with $L$ built from the exciton amplitude, and the mixing of occupied with empty
  states in $A$, one more right-hand side of (RF 4). Rotations inside the window of the BSE
  drop out, because $\Omega$ is stationary in $A$.

## 8 $\Sigma_c$ from low to high states {#low-high}

`gw.sigma_density.density_action` gives $\Sigma_c\vert n\rangle$ of the states in the density matrix for
**all** plane waves of the orbital sphere: its elements to the bands and to everything above them,
without a sum over high states. With $X_l=\sum_\nu c_{\nu l}\,S(i\nu)$ of section 4 and $g_l$ the
exponential of the internal energy,

$$
\langle G\vert\Sigma_c\vert n\rangle=\sum_l e^{\pm E_n\tau_l}\sum_\mu\psi_n(r_\mu)\,
\Bigl[\sum_a g_l(\varepsilon_a)\,\psi_a(G'')\psi_a^*(r_\mu)\;*\;\sum_{\mu'}F_{\mu'}\,X_{l,\mu'\mu}\Bigr](G)
+\text{closure}.
\tag{RF 7}
$$

No force uses it, and it is not meant for a QSGW Hamiltonian: without a regularized kernel the
hermitized elements between states far apart in energy do not converge to the physical bands, so $\Sigma_c$
stays inside a small low block there.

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
20 % at the bottom of the valence band and 45 % at 7 eV. The clipped energy is meant for this block alone.
