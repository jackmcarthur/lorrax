# Ladder vertex corrections

`screening_diagrams = w_bse` The screened interaction with the electron–hole ladder, from matrix-free products with the Bethe–Salpeter Hamiltonian.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Vertex corrections in W {: #vertex }

The RPA screens the Coulomb interaction by independent electron–hole pairs. When the electron and the hole of each virtual pair attract each other, the response of the system grows, and the screened interaction changes accordingly. In the language of diagrams this attraction is the ladder series of the two-particle vertex, the same series that produces bound excitons in the Bethe–Salpeter equation [1, 2].
{: .intro }

In a self-consistent GW calculation, RPA screening underestimates the dielectric response, and quasiparticle gaps come out too large. Including the electron–hole ladder in $W$ corrects much of this error [3, 4]. The [analytic structure of W](w-structure.md#resolvent) makes the correction a change of Hamiltonian. The correlation part of $W$ is a resolvent between pair potentials,

$$
W^c_\bq(z)=\phi_\bq\,(z-H_\bq)^{-1}\sigma\,\phi_\bq^\dagger,\qquad \phi_{mn\bk\bq}(\mu)=\sum_{\mu'}V_\bq(\mu,\mu')\,\psi^*_{m\bk}(\br_{\mu'})\,\psi_{n\bk+\bq}(\br_{\mu'}) \tag{1.1}
$$

with $\sigma$ the occupation differences. With $H_\bq=H^{\mathrm{RPA}}$, the transition energies plus the Coulomb exchange, (1.1) is the RPA screened interaction. With $H_\bq=H^{\mathrm{BSE}}$, which adds the direct term of the statically screened interaction $W(0)$, it is the screened interaction with the full ladder of electron–hole attraction. The second choice is the vertex-corrected $W$ of quasiparticle self-consistent GW with ladder diagrams [4]. LORRAX evaluates it in a one-shot calculation, with the RPA $W(0)$ as the static rung and $\Sigma=iGW$. It does not iterate the ladder to self-consistency as in [4], and the self-energy itself carries no vertex. The size and sign of the correction for a given material therefore have to be calculated.

## <span class="n">2</span> Resolvent solves with matrix-free products {: #products }

`bse.bse_stack_matvec.build_bse_stack_matvec`
{: .in-code }

$H^{\mathrm{BSE}}_\bq$ is never formed. A Krylov solver needs only products $HX$ with a block of trial vectors, and each product is assembled from the ISDF quantities. The exchange term encodes $X$ into a density on the $N_\mu$ points, applies $V_\bq$ and decodes it. The ladder term builds the pair amplitude $\Phi_\bk(\br_\mu,\br_\nu)$, multiplies it by $W_\bR(\mu,\nu)$ after an FFT over the k grid, and transforms back ([BSE theory §3](../drivers/bse/theory.md#hx)). For $N_t=n_vn_cN_k$ transitions at one $\bq$, one product costs

$$
\mathcal C_{HX}\sim N_kN_\mu^2\,(n_v+n_c)+N_\mu^2\,N_k\log N_k,\qquad \mathcal M_{HX}\sim 16\,N_\mu^2N_k\ \text{bytes} \tag{2.1}
$$

for the band contractions, the k-convolution and the storage of $W_\bR$ and one $\Phi$. These are leading global terms, divided over the processor mesh. A two-component calculation multiplies the $\Phi$ storage by four, and the Krylov vectors and their deflation add to it. For each probe direction $r$ on the points, the applied resolvent $(z-H_\bq)^{-1}\sigma\phi^\dagger_\bq r$ follows from GMRES at each $z$, one product per iteration. Every solve checks its true residual, and every frequency, probe column and derivative adds solves.

### <span class="n">2.1</span> Resonant and antiresonant branches {: #branches }

At finite $\bq$ the resonant pair is $c(\bk+\bq)\,v(\bk)$ and the antiresonant pair is $v(\bk+\bq)\,c(\bk)$. The two branches keep their own band values, energies and density vertices, and the source and readout of (1.1) use the same vertices as the Hamiltonian. No time-reversal pairing of the branches and no real-orbital assumption enter the operator. Whether the resulting response is even in $z$, as the [tangential W model](tangential-w.md) requires, is checked on the computed samples.

### <span class="n">2.2</span> Spin-restricted scalar wavefunctions {: #scalar-spin }

For a nonmagnetic closed shell without spin–orbit coupling, the Bethe–Salpeter Hamiltonian separates into a singlet and three equivalent triplets [5]. With the bare exchange $V$ and the screened direct attraction $W_d$, their resonant blocks are

$$
A_S=D+2V-W_d,\qquad A_T=D-W_d \tag{2.2}
$$

and the coupling blocks carry the same exchange weights, 2 and 0. The charge vertex is the identity in spin space. It projects onto the normalized singlet with amplitude $\sqrt2$ and has no projection onto any triplet, so $W=v+v\chi v$ needs only the singlet resolvent. The spin sum supplies the factor 2 of the charge response and does not multiply the screened direct rung. `w_bse` on a scalar WFN solves this singlet problem. The optical `spin_triplet` flag of the BSE driver selects a separate excitation problem, and triplet fluctuations in the self-energy would need a spin-resolved vertex beyond $\Sigma=iGW$.

### <span class="n">2.3</span> Frequency treatments and the head {: #head }

Under `compute_mode = tangential`, the resolvent solves supply $W^c$, its exact derivative $\partial_sW^c$ and the high-frequency moments of the [tangential W model](tangential-w.md). The moments come from the ladder Hamiltonian itself, $M_1=\mathcal CH\mathcal B/2$ and $M_3=\mathcal CH^3\mathcal B/2$ in the transfer-function form of [Analytic structure of W §4](w-structure.md#transfer). The RPA formulas (3.2) of that page do not apply to them. The GMRES tolerance is set below the tolerance of the tangential fit, and a solve that misses it refuses (`GATE ladder_tangential_solve`) instead of entering the fit. The common tangential constructor and the common self-energy then proceed as for the RPA.

The long-wavelength head comes from the same Hamiltonian. Velocity matrix elements give the source and readout of a $3\times3$ tensor $\Xi(z)$, which already contains the microscopic local fields and the static direct rung. Only the macroscopic Coulomb channel is missing from it, so the head restores that channel once and then averages over the singular cell,

$$
\bar W^c_{00}(z)=\Big\langle\frac{v(\bq)^2\,q_a\Xi_{ab}(z)\,q_b}{1-v(\bq)\,q_a\Xi_{ab}(z)\,q_b}\Big\rangle_{\mathrm{mBZ}} \tag{2.3}
$$

A second fold with the RPA wings and body would count the local fields twice ([the q → 0 head §1.4](q0-head.md#sources)). The same completion gives the derivative and the moments of the head, whose $z^{-4}$ coefficient contains the square of the leading microscopic moment. Under the tangential model the head is fitted by a positive scalar pole sum on its own samples. The fit is checked against held-out values and derivatives, the static limit, the inverse-frequency moment that Σ uses and the high-frequency moments, and it refuses rather than adjusting poles or residues. These checks cover the sampled frequencies only and are not a uniform error bound on the real axis. The tangential ladder head refuses the constant overrides `vhead`, `whead_0freq` and `whead_imfreq` and the analytic sphere of `head_minibz_average = true`. Every `w_bse` run refuses `mc_average_placement` other than `off`.

`w_bse` runs under `cohsex`, `gn_ppm`, `mpa` and `tangential`. The [keyword entry](../drivers/gw/keywords.md#screening_diagrams) lists the refusals.

## <span class="n">3</span> Cost against a dense kernel {: #scaling }

The dense alternative builds the kernel as an $N_t\times N_t$ matrix at every $\bq$ and inverts or diagonalizes it, at $16N_t^2$ bytes and $\mathcal O(N_t^3)$ operations. The matrix-free cost grows as $N_k\log N_k$ per $\bq$, where the dense one grows as $N_k^2$ in memory and $N_k^3$ in time. Because the products never restrict the transition space, the resolvent runs over every pair of the $\chi^0$ band sum. In effect the Bethe–Salpeter equation is solved over hundreds of bands, and the screened interaction is converged with respect to the choice of transition subspace. The band window itself still has to be converged. The full cost of the response also counts the probe columns, the frequencies and the Krylov iterations, with their orthogonalization and stored vectors.

| One $\bq$, $n_v=100$, $n_c=900$, $N_k=12^3$, $N_\mu=4000$ | Memory |
|---|---|
| Dense kernel, $N_t=1.56\times10^8$, complex128 | $16N_t^2\approx3.9\times10^{17}$ bytes, 0.39 EB |
| Matrix-free: $W_\bR$ and one $\Phi$ | $2\times16N_\mu^2N_k\approx0.88$ TB |
| Matrix-free: band values $\psi$ at the points | $16N_k(n_v+n_c)N_\mu\approx0.11$ TB |

The matrix-free rows count only the listed tensors for one scalar trial vector and are not a prediction of the peak memory, to which spinor branches, the probe width and the Krylov storage add. The dense kernel would be needed at every irreducible $\bq$, and its diagonalization would take about $N_t^3\approx4\times10^{24}$ operations.

## <span class="n">4</span> In LORRAX {: #lorrax }

[`screening_diagrams`](../drivers/gw/keywords.md#screening_diagrams) selects the diagrams of $W$. `w_rpa` is the Dyson equation of [GW theory §2.4](../drivers/gw/theory.md#scr-w). `w_bse` evaluates (1.1) with $H^{\mathrm{BSE}}$, and `w_rpa_resolvent` evaluates it with $H^{\mathrm{RPA}}$, which reproduces the Dyson result and serves as a check of the resolvent route. The keyword entry lists the frequency treatments each choice supports.

`w_bse` runs one-shot only. `qp_solver = self_consistent` refuses beside it, because every map would need its own RPA rung. It needs an insulator, an orbit-closed centroid set and a WFN on which time reversal holds. On a two-component WFN that verdict is read from the QE `data-file-schema.xml` ([Symmetry record](../using/inputs-from-dft.md#schema)). Without a matching schema time reversal counts as broken and the run refuses (`GATE w_bse_requires_measured_trs`), even for a nonmagnetic crystal; the refusal then says that there is no evidence either way and names the files to link beside the WFN. An input file with `bispinor = true` refuses (`GATE w_bse_bispinor_uncertified`): the ladder is tested on scalar and two-component WFNs only.

**What later runs read.** The self-energy uses the ladder $W$ at every frequency and in the $\bq\to0$ head. The static $W(0)$ inside $H^{\mathrm{BSE}}$ is the RPA one, and it is the $W(0)$ the ISDF tensor file keeps: `W0_qmunu`, `whead` and `W0_lr` carry the attribute `screening_diagrams = w_rpa`, and the file attribute `gw_screening_diagrams = w_bse` records the $W$ of the self-energy. Under `cohsex` and `gn_ppm` the file also keeps the ladder $W(0)$ of the self-energy, as `W0_ladder_qmunu` with its head `whead_ladder`. A BSE or TD-aGW run reads the RPA $W(0)$ unless its input file sets [`bse_screening_diagrams = w_bse`](../drivers/bse/keywords.md#bse_screening_diagrams); the BerkeleyGW exports and the downfold always read the RPA one, and the [kernel export](../drivers/berkeleygw-export.md#bsemat) refuses an input file that sets `bse_screening_diagrams = w_bse` (`GATE bsemat_ladder_w0`). Each reader prints a `W0 provenance:` line that names the $W$ it read.

**Cost and progress.** The stage solves $N_\mu$ probe columns at every irreducible $\bq$ and every $z$. Each column takes a few GMRES iterations, and one iteration is one product (2.1). The stage prints its size once, then one line per solved block of columns with the iteration count, the residual, the wall time and an estimate of the time left. Screening-stage times measured on one node with four A100 GPUs, for silicon with spin–orbit coupling under COHSEX (one $z$, `head_correction = off`):

| $N_k$ | Bands | $N_\mu$ | `w_rpa` | `w_rpa_resolvent` | `w_bse` |
|---|---|---|---|---|---|
| $4^3$ | 28 | 480 | 17 s | 62 s | 203 s |
| $6^3$ | 68 | 756 | 22 s | 963 s | about 63 min, scaled from 623 of 3024 blocks |

[`ladder_probe_chunk`](../drivers/gw/keywords.md#ladder_probe_chunk) bounds the memory of a block and does not change the time.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $H^{\mathrm{RPA}}$, $H^{\mathrm{BSE}}$ | particle–hole Hamiltonian without and with the statically screened ladder |
| $\phi_{mn\bk\bq}$, $\sigma$ | pair potential; occupation differences |
| $\Phi_\bk(\br_\mu,\br_\nu)$, $W_\bR(\mu,\nu)$ | pair amplitude of a trial vector; static $W$ on the lattice vectors of the k grid |
| $N_t$, $n_v$, $n_c$, $N_k$, $N_\mu$ | transitions at one $\bq$; occupied and empty bands; k-points; ISDF points |

## References {: #refs }

1. G. Strinati, Riv. Nuovo Cimento 11, 1 (1988). doi:10.1007/BF02725962
2. G. Onida, L. Reining and A. Rubio, Rev. Mod. Phys. 74, 601 (2002). doi:10.1103/RevModPhys.74.601
3. M. Shishkin, M. Marsman and G. Kresse, Phys. Rev. Lett. 99, 246403 (2007). doi:10.1103/PhysRevLett.99.246403
4. B. Cunningham, M. Grüning, D. Pashov and M. van Schilfgaarde, Phys. Rev. B 108, 165104 (2023). doi:10.1103/PhysRevB.108.165104
5. M. Marsili, A. Molina-Sánchez, M. Palummo, D. Sangalli and A. Marini, Phys. Rev. B 103, 155152 (2021). doi:10.1103/PhysRevB.103.155152
