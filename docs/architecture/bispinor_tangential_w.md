# Tangential W for bispinor sectors

`bispinor_gw = full_tangential` screens the four-current interaction with one
ordered tangential model per Lorentz sector (`CC`, `TT`, and shared `CT`/`TC`).
Theory: [tangential W](../theory/tangential-w-model.md) and
[bispinor GW](../theory/bispinor-gw.md); shared scalar bank/pencils/schema:
[tangential model](tangential_model.md).

Notation: square mesh $P = P_x P_y$; $n_q$ irreducible parents (`n_q_irr`);
charge family $C$ ($n_C$ centroids, $n_{CC} = n_C$) and current family $T$
($n_T$ centroids, $n_{TT} = 3 n_T$); sector pole budget $K_S = \lceil n_S\rceil$
(`production`); round pencil side $R_S$; kept-span carrier $c_S = \texttt{face\_ritz\_carrier}(K_S)$;
parents/round $N$; per-rank budget $\mathcal B$ ([memory model](memory-model.md#budget)).

## 1 Sector model and carrier

With Hermitian signed Coulomb-gauge propagator $V$, paramagnetic response
$\chi_p$, and diamagnetic contact $D$, $W = (I - V(\chi_p - D))^{-1}V$ has
high-frequency limit $U = W_\infty = (I + VD)^{-1}V$. $W - U$ splits into
endpoint sectors `CC`, `TT`, `CT`, `TC` (each in ordered form):

$$W_{AB,+}(q,\tau) = B_A(q)\,\operatorname{diag}\!\left(\frac{e^{-i(\Omega_j - E_{\rm ref})\tau}}{2\Omega_j}\right)B_B(q)^\dagger, \qquad
W_{AB,-}(q,\tau) = \bar B_A(-q)\,\operatorname{diag}(d_j(\tau))\,B_B(-q)^{\mathsf T}. \tag{S 1--S 2}$$

`CC` and `TT` keep separate pole sets; `CT` and `TC` share one pole set on the
joint `CC`/`TT` span (`TC` is not stored since $W_{TC} = \text{partner}_{CT}^{\mathsf T}$).
The instantaneous constant $U - V$ is stored separately and contracted once in
$\Sigma$. Each sector gates positive retained $\mathcal H$ on its own span
(`_sector_gates`; scalar passivity does not apply to signed $V$). A numerical
treatment ceiling $\Omega_{\rm treat} = 2[\max E_{{\rm cond},\chi} - \min E_{\rm val}]$
deactivates higher poles ($b=0, \Lambda=1$ Ry²; `GATE tangential_sector_treatment_{census,order,empty}`;
held across SC maps until span exceeds it).

**Carrier (`PhotonBasisLayout`):** charge vertices act on $[\psi_L; 0]$ ($n_C$
centroids) and current vertices on kinetic-balance lifts ($n_T$ centroids; never
merged). Operators live on mesh-interleaved $C \oplus T_1 \oplus T_2 \oplus T_3$
faces `P(None,'x','y')`. Sector reads reorder rows (`_sector_indices`: `CC` =
$n_C$, `TT`/T-side of `CT` = $\mu$-major $3 n_T$, pad rows zeroed) so scalar
pencil/reduction/gates apply unchanged. Retained ranks snap to `port_extent`
(extent ladder) for cross-map executable reuse.

## 2 The photon bank

`compute_photon_bank` (`gw.response_bank`) reuses the scalar producer
([tangential model §2](tangential_model.md#2-the-response-bank)) to store per
parent: dense $W - W_\infty$ and $\partial_s W$, ordered moments $M_0 \dots M_3$,
constant $W_\infty - V$, and producer-selected line + cross (`CT`/`TC`) panels
(`sector_line_selection`). Every map rebuilds $\Pi_{\rm FD}(0, 0)$; under
`head_correction = full`, the bank injects the direct $\Gamma$ head $W_h - V_h$
into every sample via packed $\zeta(G=0)$ vectors
([four-current heads](../theory/four-current-head-corrections.md#direct-bulk-head)).
Residence and schema match [tangential model §1](tangential_model.md#1-one-map)
and [store schema](tangential_model.md#7-store-schema).

## 3 Route and rounds {#sector-route}

`sector_route` (`gw.tangential_sectors`) fixes the route once upfront from
recipe shapes and $\mathcal B$ ([memory model](memory-model.md#routes)):
- **`q-local`:** `sector_execution` prices one whole parent per rank for `CC`,
  `TT` beside `CC`, and `CT` beside both at conservative sides
  (`constructor_side_upper_bound`). If all fit, runs rounds of $N = P$ parents
  in batch layout `P(('x','y'),...)` (exception: if $n_q \ge P$ and CT
  selection passes, admits CT `q-local` at actual spans with a warning).
- **`staged` face rounds:** otherwise runs balanced face rounds of
  $N_{\rm rounds} = \lceil n_q / \min(n_q, P)\rceil$, $N = \lceil n_q / N_{\rm rounds}\rceil$
  parents ($N$ set by $P$, not budget; single round when $n_q \le P$).

## 4 Construction (q-local and staged)

- **`q-local` round:** runs `CC`, `TT` (`gw.tangential_local.reduce_round`,
  keep cut $10^{-5}$), then `CT` (`construct_cross_sector_round`) with rank-local
  dense `eigh`.
- **Staged round (`staged_round`):** runs `TT`, `CC` beside `TT` outputs, then
  `CT` from both, releasing diagonal selection panels before `CT` reduction:
  1. **Selection & `pack_panels`:** reads $N$ parents on face, selects infinity
     and state directions ([tangential model §3](tangential_model.md#3-directions)),
     and scatters variable-count panels into fixed-shape `[\text{slots}, n_S, F]`
     accumulators (`pack_panels`: host inverts $\pi_b$ per panel so each packed
     column has one writer; complex values are held as `(re, im)` reals to avoid
     XLA:GPU's >64-bit scatter loop; face path uses one `all_to_all('y')`
     slab round-trip; [dense LA layouts](dense_linear_algebra.md#2-layouts-and-the-moves-between-them)).
     $F$ is grow-only across rounds/SC maps so round programs never recompile
     when line-site counts change. `CT` packs its cross spans identically via
     `_pack_cross_spans`, fixing `_cross_pencil_equations` by the two extents
     and spans alone.
  2. **Tile-interleaved block order:** pencil axes store logical blocks
     $B_1, \dots, B_m$ (originals, mirrors, $k_0/k_1$ infinity, $w/v$ halves,
     `C`/`T` spans; each size $s_i$ a multiple of $p$) interleaved per rank row
     and column:

     $$\big(\, B_1^{(b)} \;\big|\; B_2^{(b)} \;\big|\; \cdots \;\big|\; B_m^{(b)} \,\big), \qquad
     B_i^{(b)} = B_i\big[\, b s_i / p,\; (b + 1) s_i / p \,\big). \tag{S 4b}$$

     Block joins/splits (`tile_join`, `tile_split`, `tile_block`) and
     paired-basis formation ($w = (X(z)+X(-z))/2$, $v = (X(z)-X(-z))/2z$) are
     100% local, and adjoints take one diagonal `ppermute` (`tile_adjoint`),
     keeping optimized HLO op counts constant across $2\times 2$ to $8\times 8$
     meshes ([dense LA §what GSPMD emits](dense_linear_algebra.md#what-gspmd-emits)).
     Host tables enter this order once via `interleave_tables`.
  3. **Decoupled GEMM & `eigh` stages (`face_reduce_decoupled` / `face_cross_decoupled`):**
     cuts the ordered reduction at its three `eigh`s into four `panel_matmul`
     GEMM stages (using `_metric_inverse_root` and `FACE_COMPILER_OPTIONS`):

     | Stage | Computes | Following `eigh` (side) |
     |---|---|---|
     | `paired_members` | Equilibrated paired-basis members of $(G, H, O)$ | $H'_{vv}$ ($R_S / 2$) |
     | `keep_stage` | $H'_{vv}$ keep cut + $K_S$, metric correction, restricted pencil | Schur complement ($c_S$) |
     | `paired_stage` | Schur cut, $Y = L^{-H}$ on kept span, metric correction | $Y^\dagger G_r Y$ ($2 c_S$) |
     | `output_stage` | Ritz outputs, signed/positive models, zero-Ritz policy, pole sort | — |

     `CT` (`staged_cross`) assembles its joint pencil per sub-batch into one
     compacted stack (`_assemble`), releases diagonal selection panels, and runs
     keep/output stages around two `eigh`s at joint side $K_{CT}$. Each GEMM stage
     picks sub-batch width $w \in \{N, \lceil N/2\rceil, \dots, 1\}$ fitting
     $\mathcal B$ (`stage_width`); each `eigh` stack runs route (c) when
     $\text{boundary} + \text{held}_S + 8 m^2 \cdot 16\lceil N/P\rceil + \text{live} \le \mathcal B$,
     else whole-mesh with a warning (`staged_eigh`).
- **Gates:** diagonal reductions refuse on `orientation_paired`,
  `gram_diagonal_positive`, `gram_valid`, `retained_metric_positive`, or
  zero-Ritz policy (`GATE tangential_sector_*`, `GATE tangential_sector_rounds`).

## 5 Store schema and residence {#sector-store}

Each map writes four `lorrax.tangential.v1` models (`CC`, `TT`, `CT_C`, `CT_T`;
`factor [q, μ, comp, K]` with `comp = 3` for `TT`/`CT_T`, `1` otherwise; `CT_C`
and `CT_T` share poles) bound with the bank's constant by manifest `sectors.json`
(`lorrax.tangential-sectors.v1`). All four stay device-resident
(`admit_resident_model`) when their retained bytes + 1 copy fit half the device
budget without changing constructor route; otherwise they write to files.
`write_restart_tensors = true` persists `W0_qmunu` $= V + W_{c,CC}(0)$ from `CC`
alone (`sector_static_wc`) on V's parent wedge for [BSE](bse.md).

## 6 The $\Sigma$ consumer {#sector-sigma}

`compute_sector_sigma` (`gw.mpa.sector_sigma`) integrates `CC`, `TT`, and fused
`CT + TC` (`fused_mixed_tau_factory`: `CT` $W$ synthesized once per $\tau$, `TC`
is one $X \leftrightarrow Y$ transposed pair) using one unified $\Sigma$ rule
set on the union of `CC`/`TT`/`CT` poles:
1. **Per $\tau$ node:** `sector_synthesis` forms $W(\tau)$ on irreducible
   parents (hole branch via q-negated `hole_tables`, no full-$q$ $W$);
   `sector_node` runs orbit-closed row passes (`TILE_BYTES`), local active-range
   4-spinor parent Green GEMM, Mode-8 Lorentz `kconv` unfolding $G$ and $W$ on
   load ([kconv](kconv.md#unfold-consumers)), and band projection ending in one
   `reduce_scatter`. Band extrapolation brackets `CC` only
   ([four-current extrapolation](../theory/band-extrapolation.md#four-current)).
2. **Constant, bare exchange & head:** `instantaneous_sector_sigma` contracts
   $U - V$ once with the equal-time occupied projector; bare $\Sigma_x$ lives in
   [four-current wiring](four_current_wiring.md). Under `head_correction = full`,
   the direct $\Gamma$ head is already inside sector poles (missing head refuses
   with `GATE tangential_sector_head`).
3. **Factor placement (`_tangential_memory_schedule`):** one class is live at a
   time, delegating `factor_layout` (`axis` / `local` / `face`) to
   `choose_tangential_w_layout` ([tangential model](tangential_model.md)) and
   admitting every kernel + cuFFT scratch into `CapacityLedger`
   (`GATE tangential_capacity`).

## 7 Byte budget reference (CrI₃ 24×24, P = 64) {#sector-byte-budget}

Reference staged budget on 8×8 A100-80GB ($\mathcal B = 72.0$ GB/rank, $n_q = 61$,
$n_{CC} = 3328$, $n_{TT} = 5184$, $K_{CC} = 5991$, $K_{TT} = 9332$; bank 43.6 GiB/rank
streams to per-rank files; `q-local` rejected at 155.8 GB TT / 212.7 GB CT → 1
staged round of $N = 61$):

| Sector | Pencil side $R_S$ / $c_S$ | Stage width $w$ | Stacks + held (GB/rank) | Tightest `eigh` side $m$ (route-(c) + boundary) |
|---|---|---|---|---|
| `CC` | 19264 / 6144 | 16 | 21.3 | 12288 (`19.3 + 6.1 = 25.5` GB) |
| `TT` | 25856 / 10240 | 4 | 43.7 | 20480 (`53.7 + 16.4 = 70.1` GB; overflows to mesh on tighter cards) |
| `CT` | 17408 (joint $K$) | 4 | 25.4 | 17408 (`38.8 + 11.5 = 50.3` GB) |
