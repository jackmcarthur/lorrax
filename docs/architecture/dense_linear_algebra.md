# Dense solves and GEMMs on P devices

Every GW stage ends in dense linear algebra on matrices whose side is the
centroid count: the W Dyson solve, the ζ factors, the eigensolves of
htransform, QSGW and the tangential constructor, and the GEMMs between them.
This page derives where each of those operations runs on a mesh of $P$
devices: the sizes that decide it, the layouts and the exchanges between them,
the distributed product, the two eigh routes, the inverse roots, the memory
rule they are priced against, what changes numerically between routes, which
engine serves each platform, and which stage takes which plan. It ends with
CrI3 24×24 at P64. The caller contract of every function named here is
[`distrib_la`'s API](../services/distrib_la/api.md); which library serves which
request is [its backends page](../services/distrib_la/backends.md). Code is cited
as `file:line` at `b3147d82c`; read the file rather than the number.

## Symbols

| symbol | meaning |
|---|---|
| $P = p \times p$ | devices on the square mesh, axes `x` and `y` |
| $n$ | side of one matrix (a padded centroid count, a pencil side, a band count) |
| $B$ | matrices in one stack: q parents, k points, or a constructor round |
| $B_p = \lceil B/P\rceil P$ | the stack padded to the device count |
| $s = 16$ B | one complex128 element |
| $\mathcal B$ | the planner budget per device ([memory model](memory-model.md#budget)) |

## 1 Sizes and the square mesh

One $n \times n$ complex matrix holds $s n^2$ bytes. Spread over the whole mesh
it costs $s n^2/P$ per device; held whole it costs $s n^2$ on the device that
holds it. A stack of $B$ matrices costs $s B n^2/P$ per device either way, if
the stack is split evenly. Every placement decision on this page is the
comparison of a few such numbers with $\mathcal B$.

Work scales differently. An eigensolve or LU of one matrix is $O(n^3)$; a
distributed library splits that over $P$ devices but pays a fixed
per-call charge for its communication, so a stack of $B$ matrices on the mesh
costs $B$ sequential solves. Whole matrices per device run $\lceil B/P\rceil$
solves concurrently with no communication inside a solve. When a whole matrix
fits one device, the second is faster for every stack with $B \gtrsim 1$
([capacity route](../services/distrib_la/backends.md#capacity-route)).

LORRAX builds only square meshes ($P_x = P_y = p$; a non-square $P$ refuses at
start-up, [decisions](decisions.md)). On a square mesh the transpose of a face
tile is the tile at the mirrored grid position, so a transposed operand moves
by one `ppermute` and a local transpose, never a distributed transpose; and
the block-cyclic eigensolver's square-grid requirement always holds.

## 2 Layouts and the moves between them

A matrix stack lives in one of four layouts
([API: the mesh and the layouts](../services/distrib_la/api.md#the-mesh-and-the-layouts)):

| layout | `PartitionSpec` | per device | used for |
|---|---|---|---|
| face | `P(None,'x','y')` | $(B, n/p, n/p)$ | every large object at rest; distributed GEMM and eigh |
| slab | `P(None,('x','y'),None)` | $(B, n/P, n)$: whole rows | column selections and joins, between two exchanges |
| batch | `P(('x','y'),None,None)` | $B_p/P$ whole matrices | rank-local solves (route (c)); resident factors |
| local | replicated, or whole per-q tiles on their q owner | whole matrices | the `linalg = local` plan of a small solve |

The face, slab and batch layouts hold the same $s\,B n^2/P$ bytes per device.
The moves between them are explicit `shard_map` exchanges, so every byte
crosses the network once and GSPMD never sees a move it could lower as
replicate-then-partition.

**Face to batch.** Route (c)'s move is one `all_to_all` over both axes
`('x','y')`. It splits the stack and joins the $(n/p)^2$ tiles of every rank
into whole matrices. The way back is its literal inverse
(`_face_to_batch`, `_batch_to_face`,
`services/distrib_la/src/distrib_la/_batch_reshard.py:122,138`; the step table is
[API § batched routes](../services/distrib_la/api.md#batched-routes)). Each device
sends and receives about $s\,B_p n^2/P$ bytes per direction. The move is not a
tile permutation, which is why it is written by hand. Ragged stacks are
zero-padded to $B_p$; a zero pad matrix returns zeros.

**Face to slab.** One `all_to_all` over `y` splits a face tile's $n/p$ rows
into $p$ blocks and joins the $p$ column blocks of its mesh row in global
order. Rank $(x, y)$ then holds rows $[x\,n/p + y\,n/P,\ x\,n/p + (y+1)\,n/P)$
with every column. Rows are zero-padded to a multiple of $p$ inside the tile
first. The inverse exchange returns the face.

**Selections and concatenations.** Taking rows or columns of a face operand
(selecting directions, sorting poles, assembling unequal blocks) goes through
the slab (`_reindex_sharded_axis`, `src/common/staged_reshard.py:649`). The
blocks' local tiles are joined on the rank. One `all_to_all` moves the join to
the slab. A static local take (`_block_major_order`, `:737`) puts the joined
axis in block order and makes any selection. One `all_to_all` returns the face.
A call therefore makes two exchanges whatever its block count, and joins its
blocks into one buffer the size of the joined output. A sharding constraint
on a global `take` can let GSPMD gather the operand onto one mesh axis.

**Placing panels.** A tangential round joins $S$ state panels $[B, n, r_s]$ and
takes each slot's pencil columns from them
([bispinor sectors §5.2](bispinor_tangential_w.md#5-construction), equation S 4a).
`pack_panels` (`src/gw/tangential_local.py:286`) does this one panel at a time,
before the round's programs, into row-major accumulators: packed column $f$ of
slot $b$ is row $bF + f$, a complex value held as its (re, im) reals. In the batch
layout each rank scatters its own slots' panel columns and no byte moves
between ranks. On the face the accumulators are slabs, each rank holding whole
pencil rows of every slot: each panel moves face to slab, the same bytes as its
tile, and is scattered locally at host-computed destination columns, and each
finished field moves slab to face once. The programs are fixed by the layout,
the panel width and $F$, never by $S$, so a later SC map with more line panels
makes more calls and no new program.

**Tile-interleaved blocks.** When a face matrix's axis is a run of logical
blocks, each a multiple of $p$, the tangential face pencils hold it in the
tile-interleaved order: rank row (column) $b$ holds the $b$-th $1/p$ of every
block, in block order ([bispinor sectors §5.2](bispinor_tangential_w.md#5-construction),
equation S 4b). Joining or splitting blocks is then every rank's own
concatenation or slice of its tiles. The adjoint is the tile at the mirrored
grid position, one `ppermute` across the grid's diagonal, because rows and
columns share the order. An eigensolve sees a symmetric permutation $PAP^\mathsf T$
of the whole-order matrix, so either route returns the same spectrum with
eigenvectors $Pu$. The tile algebra lives in `src/gw/tangential_pencil.py:39`.

### What GSPMD emits {#what-gspmd-emits}

A face program written in global view (slices, concatenations, `a + a^\dagger`,
masks on face operands) is partitioned by GSPMD. Its collectives can be read off
the optimized HLO and split by origin. Those whose `op_name` ends in a JAX
collective primitive come from `shard_map` regions: `panel_matmul`'s SUMMA, the
slab exchanges, the tile algebra and route (c). The rest GSPMD inserted. The
census below covers the staged sector programs at CrI3 24×24 P64 shapes: TT side
25856, $n_{TT}$ 4992, stage width 4; CT joint side 17408, stage width 4. They were
compiled on CPU host meshes. Bytes are received per device per execution, with
in-loop collectives weighted by their trip counts (claims 4121 and 4133).

| program | optimized ops (2×2 / 4×4 / 8×8) | GSPMD collectives at 8×8 | GB/device at 8×8, GSPMD vs explicit |
|---|---|---|---|
| TT stage 1 (members) | 1989 / 1989 / 1989 | 16 | 0.61 vs 7.5 |
| TT stage 2 | 3612 / 3612 / 3537 | 16 | 0.29 vs 35.2 |
| TT stage 3 | 1964 / 1964 / 1964 | 6 | 0.0 vs 49.7 |
| TT stage 4 | 3621 / 3783 / 4199 | 31 | 0.38 vs 13.8 |
| CT pencil | 3583 / 3583 / 3587 | 1 | 0.0 vs 30.1 |

What remains outside the tile algebra:
- **The finite block's transpose:** one collective-permute, 0.6 GB in stage 1.
- **Stage 2's eigenvector slice** `u[..., -width:]`: 9 collective-permutes, 0.29 GB.
- **Stage 4's pad** of the model columns to the pencil side: 15
  collective-permutes, 0.37 GB.

Stage 1 and the CT pencil take their state columns packed, so neither joins a
panel and neither holds an `all_to_all`. Their explicit collectives are the
SUMMA all-gathers and the tile algebra's `ppermute`s, and `panel_matmul`'s own
program is flat in the mesh (§3, claim 4110).

## 3 The distributed product: SUMMA and `batch_gram`

A face product forms $C_q = A_q B_q$ for every $q$ of a stack of $B$ matrices,
with $A_q$ of shape $(m,k)$, $B_q$ of shape $(k,n)$, and all three on the face.
On the $p \times p$ mesh write $k_\ell = k/p$ for the contraction columns of
one owner block, and $M_x$, $K_y$, $N_y$ for the $x$-th or $y$-th block of the
row, contraction and column ranges ($m/p$, $k_\ell$ and $n/p$ indices). Rank
$(x,y)$ holds $A_q[M_x,K_y]$ and $B_q[K_x,N_y]$, and its output tile
$C_q[M_x,N_y]$ needs the $A$ blocks of its mesh row and the $B$ blocks of its
mesh column. `distrib_la.panel_matmul`
(`services/distrib_la/src/distrib_la/_panel_matmul.py:29`) delivers them as a
batched 2-D SUMMA inside one `shard_map`.

**Interleaved panels.** Panel $j$ takes the same $w$ local columns
$[jw,(j+1)w)$ of every owner block, the global set
$K^{(j)} = \{\,i k_\ell + jw + t : 0 \le i < p,\ 0 \le t < w\,\}$. One
`all_gather` of $A$'s slice over `y` and one of $B$'s over `x` give rank
$(x,y)$ both $A_q[M_x,K^{(j)}]$ and $B_q[K^{(j)},N_y]$ in the same column
order, so the tile is a sum of local GEMMs with no reduction after it:

$$
C_q[M_x,N_y] = \sum_{j=0}^{n_p-1} A_q[M_x,K^{(j)}]\; B_q[K^{(j)},N_y] .
\tag{D 1}
$$

Every $q$ of the stack rides in each exchange and in each local GEMM: one
collective per panel, not per $q$. The next panel is gathered while the
current one is multiplied, so two panels are live:

$$
\text{panel bytes per device} = s\,B\,2pw\,\Big(\frac{m}{p} + \frac{n}{p}\Big)
\le \texttt{panel\_bytes} .
\tag{D 2}
$$

The width also obeys $pw \le k_\ell$, so a gathered panel never exceeds one
owner block and no device holds a contraction-complete row or column. With
$w_{\max}$ the largest width that meets both bounds, the panel count is
$n_p = \lceil k_\ell / w_{\max} \rceil$ and the width is the even split
$w = \lceil k_\ell / n_p \rceil$ (`_interleaved_width`, `_panel_matmul.py:121`).
Since $pw \le k_\ell$, $n_p \ge p$. Flops per device are $8Bmnk/P$; the
exchanges are $O(sB(m+n)k/p)$ per device.

### The panel loop {#the-panel-loop}

**Zero-padded K.** The split leaves $d = n_p w - k_\ell$ columns,
$0 \le d < \min(w, n_p)$, by which the last panel would run past its block.
Its window is held at $[k_\ell - w, k_\ell)$ instead. The first $d$ columns of
that window were panel $n_p - 2$'s, and they are zeroed in $A$'s slice before
the gather (`gather`, `_panel_matmul.py:255`). Each block is therefore read as
$n_p w$ columns, $d$ of them inert zeros: $k$ is padded to a whole number of
panels without a padded copy of any tile, and the padding is less than one
panel. A zero column adds an exact zero, so (D 1) changes only in summation
order. On CPU host meshes (2×2 and 4×4, 1 to 9 panels, every operand option),
105 of 144 products equal main's bit for bit, and the rest agree to
$2.7\cdot10^{-16}$ relative (claim 4110).

**One scan.** A prologue gathers panels 0 and 1 and multiplies panel 0 into a
fresh output tile, so no zero fill runs. One `lax.scan` then gathers panel
$j+1$ and multiplies panel $j$ at each step. An epilogue multiplies the last
panel, which has nothing left to prefetch (`_panel_matmul.py:300`). Every step
has the same shapes, so the compiled per-device program is the same for every
$n_p \ge 4$, and so for every mesh from 4×4 up. The mesh enters only through
the trip count, the tile shapes and the replica groups. A loop whose last panel
had another width would carry a fourth product site, with its own slices and
GEMM, whenever $w \nmid k_\ell$. That depends on the mesh, since
$k_\ell = k/p$. Optimized HLO instructions, CPU host meshes, compile only,
CrI3 24×24 P64 sector shapes (claim 4110):

| program | 2×2 / 4×4 / 8×8, last panel narrower | 2×2 / 4×4 / 8×8, one scan |
|---|---|---|
| one product, the CT pencil's $(W_{TC}Q_C)^\dagger Q_T$: $q = 4$, $k = 4992$, $m = 18432$, $n = 24576$ | 151 / 151 / 131 | 143 / 143 / 143 |
| one product, $(4, 17408, 17408) \cdot (4, 17408, 4992)$ | 113 / 113 / 128 | 125 / 125 / 125 |
| CT keep stage (face GEMMs and their glue) | 2014 / 2014 / 2308 | 2134 / 2134 / 2134 |
| CT output stage | 488 / 488 / 560 | 524 / 524 / 524 |

The scan's fixed cost is about 12 instructions per product: the zero mask and
the held offset. A face program that still grows with the mesh grows outside
its products ([what GSPMD emits](#what-gspmd-emits)). On the XLA route (CPU),
a narrower last panel also left one accumulation unfused beside the running
sum. The uniform loop removes it: the CT keep stage's compiled temporaries at
8×8 go from 8.37 to 6.23 GB, and the CT pencil's at 2×2 from 88.5 to 67.8 GB
(claim 4110).
On CUDA the in-place GEMM already absorbed that accumulation. On the CrI3 6×6
bispinor SC deck at P4 (forced face route, maps 0–2), the uniform loop moves
$E_{\rm QP}$ by at most 0.001 µeV against main. The warm map-2 sector walls
and the run peak (25.21 GB) are unchanged (claim 4111).

**Accumulation.** With `bounds`, or with three or more panels, every panel
after the first adds into the output tile in place through the local
`beta = 1` GEMM (on CUDA `lorrax_cublas_local_active_range_gemm`, or its
prepared target over every column when there are no bounds;
`_panel_contraction`, `_panel_matmul.py:133`). A two-panel product without
bounds stays on XLA. XLA folds one straight-line `c + a @ b` into its GEMM, but
of two adjacent ones it leaves one as a separate add that holds two more output
tiles. The 3-panel scan has one trip and is inlined, which makes two adjacent
ones; this is why three panels already take the in-place GEMM.

**Options.** With `bounds`, each panel's local GEMM runs only over the row's
live contraction interval, so dead bands cost no flops. `weights` scale each
$A$ slice on its way into the gather. `partner=True` returns
$\bar A\,\mathrm{diag}(w)\,\bar B$ from the same exchange. A transposed operand
crosses the grid diagonal in one `ppermute` and is transposed locally
([API](../services/distrib_la/api.md#bounded-face-products)). Face programs
compile with XLA's latency-hiding scheduler (`FACE_COMPILER_OPTIONS`,
`src/gw/tangential_execution.py:264`), which runs the prefetched gather beside
the local GEMM.

`panel_matmul` is the only distributed GEMM: every `matmul` request runs it on
every platform. On the CrI3 24×24 sector shapes at P64 it runs 2.3–4.2× faster
than the cuBLASMp face product it replaced, at 9.2–12.4 TF/s per A100 on
$O^\dagger Q$ for TT (claim 3425). Every face Green build is the same SUMMA, at
equal peak memory to the band gather it replaced (claim 2949).

**Whole rows per device.** When the factors of $W_q = b_q\,\mathrm{diag}(w_q)\,c_q^\dagger$
already sit in the batch layout, `batch_gram`
(`services/distrib_la/src/distrib_la/_panel_matmul.py:167`) contracts each
device's own rows with the same local active-range GEMM (`_panel_contraction`),
and only $W$ moves, batch to face. It has no panel loop: the contraction axis is
whole on each device. The tangential Σ uses it when the replicated pole
columns do not fit and whole parents do
([tangential model §8](tangential_model.md)).

**The flattened mesh.** A column face `(q, R, n)` at `P(None,None,flat)` has
every column whole on one rank, so a replicated basis acts on it with local
GEMMs only: `project_out` applies $Y \leftarrow (1 - QQ^\dagger)Y$ in place,
streamed over one-tile column panels, and `replicated_gram` forms $a^\dagger b$
of row slabs with the partials added in rank order. The centroid sketch select
runs on both ([API](../services/distrib_la/api.md#flat-mesh)).

## 4 The eigh routes {#eigh-routes}

A Hermitian stack $(B, n, n)$ on the face has two routes.

**Route (c), whole matrices per device.** Move the stack to the batch layout
(§2), run the native JAX eigh on each device's $\lceil B/P\rceil$ whole
matrices, move the eigenvectors back to the face
(`ROUTE_BATCH_RESHARD`). No distributed library runs. Its price beside the
operand is the route's program compiled at the abstract face stack (never run):
the input copy, the exchanges, the local solve with its workspace and the
vectors, about eight $n^2$ tiles per whole matrix a device holds
(`distrib_la.eigh_stack_bytes`).

**The capacity route, the whole mesh.** Each matrix is solved by the
platform's distributed eigensolver over all $P$ devices (cuSOLVERMp `syevd` on
CUDA, ScaLAPACK `pzheevd` on CPU), one matrix after another. Per device it
holds the vectors stack $sBn^2/P$, the values and one solve's workspace. It is
the only route for a matrix that does not fit one device.

**The decision.** `distrib_la.decide_route()` (called by `distrib_la.place()`,
`Plan.admits_local_batch()` and `distrib_la.resolve`) is the single analytic
byte-driven routing rule across CUDA, ROCm and CPU, with zero hardcoded
matrix-size thresholds and zero platform-specific timing tables:

- Single-matrix working set `analytic_op_bytes(op, n, itemsize, share=1)` (e.g.
  `8·n²·item` for `eigh`, `5·n²·item` for `solve_lu`, `4·n²·item` for
  `cholesky`): a single matrix (`B == 1`) prefers the distributed mesh once its
  single-matrix working set exceeds `SINGLE_MATRIX_DISTRIBUTE_BYTES = 3.0 GiB`
  (when a distributed provider is available) or does not fit the room.
- Batched stacks (`B > 1`): `decide_route` picks route (c) at the fewest rounds
  whose per-rank working set fits the caller's room (keeping `B` solves
  parallel across all `P` ranks rather than serializing `B` whole-mesh solves),
  and routes to the distributed mesh only when even a single local matrix per
  rank does not fit the room.
- Every routing decision is recorded once in the unified `Plan.routing_decisions()`
  ledger and printed in the GW driver's quantum-chemistry-style
  `MEMORY & ROUTING PLAN` and `ROUTING SUMMARY` tables (`gw.production_report`).

Every site asks for the whole mesh with the deck's eigh request,
`LinalgResolution.eigh_backend` (`resolve_linalg`, the one owner):
`linalg = local` asks `auto`, which is the platform's capacity eigh where one
exists and a refusal by name (`GATE eigh_capacity_route`) at the stack that
needs it where none does; `linalg = distributed` asks `distributed`, refused at
plan time where the leg has none. The tangential sectors decide each stack so
(`gw.tangential_execution.staged_eigh`); a caller that passes a room instead
lets `distrib_la` decide each stack by the same byte price
([API § eigh-stack](../services/distrib_la/api.md#eigh-stack)). Each figure is
pure arithmetic on `(op, B, n, dtype, P, room)` so every rank decides alike
with zero compile probe and zero cross-rank exchange.

**Tall-skinny QR & subspace eigensolvers (`distrib_la.chol_qr`).** Tall-skinny
orthonormalization and low-rank Gram/Hermitian reductions across active
subspaces (`LocalSubspacePlan.qr`, `CpuSubspacePlan.qr`, `XlaSubspacePlan.qr`,
`DistributedSubspacePlan.qr`), tangential response pencils
(`gw.response_pencil`), tangential direction selection (`n >= 4096`),
htransform (`bandstructure.fh_interp`) and pseudobands (`solvers.pseudobands`,
`solvers.pseudobands_v2`) use shared `distrib_la.chol_qr2` / `batched_chol_qr2`
(two-pass Cholesky-QR2 with automatic rank-deficient fallback to Householder
QR, preserving $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$ without sequential
`geqrf`/`orgqr`), `batched_gram_right_svd`, `batched_hermitian_subspace_eigh`,
and `distributed_chol_qr2`.

**At run time.** An eager route-(c) call admits the executable it runs before it
executes: the attempt's `memory_analysis` plus the solver workspace outside it
(`distrib_la.local_eigh_workspace`: CUDA's cusolverDn size query, ROCm's batched row)
against the agreed room (`lxkit.memory.room`). Over it, the call runs in twice the
rounds, each candidate compiled only when the one before is over, the largest choice
any rank made; when none fits,
the smallest runs with one warning. A caller admitted on a closed-form proposal
(`distrib_la.eigh_stack_proposal`) is held to the measured figure here.

**Checks.** No distributed eigh result is returned unchecked: eight
fixed-seed probe columns test $\|(AZ - Z\Lambda)X\|$ and $\|(Z^\dagger Z - I)X\|$
against $64\,n\,\varepsilon$, and a failure is solved again, shifted, then
gathered when it fits. Exact-zero rows are deflated to sentinels first, because
cuSOLVERMp returned wrong vectors with status 0 on such matrices
([API § dense factorizations](../services/distrib_la/api.md#dense-factorizations)).

## 5 Inverse roots: Newton–Schulz

The ordered tangential reduction needs $Z = A^{-1/2}$ of a Hermitian metric
$A$ that is the identity up to a small error. The coupled Newton–Schulz
iteration

$$
T = \tfrac12(3I - ZY), \qquad Y \leftarrow YT, \qquad Z \leftarrow TZ ,
\qquad Y_0 = A,\ Z_0 = I ,
\tag{D 5}
$$

converges to $Y \to A^{1/2}$, $Z \to A^{-1/2}$ while $d = \|I - A\|_\infty < 1$,
with $d_{\rm next} \le d^2(3+d)/4$. Each step is three batched GEMMs, so it runs on
`panel_matmul` in the face layout with no eigensolve. The iteration count is
fixed from the initial bound, $\lceil \log_2(\ln \varepsilon_t / \ln d)\rceil$,
never from an on-device residual, so every rank runs the same program
(`_metric_inverse_root`, `src/gw/tangential_reduction.py:20`). For the paired
sector metric, which is the identity to about $10^{-8}$ by construction, that is
one iteration; an eigh-based root of the same stack costs more (claim 3425).
The receipt reports $\max\|ZAZ - I\|_F/\sqrt R$. The checked eigh chain
re-orthonormalizes the vectors of a shifted retry by the related Newton–Schulz
polar iteration, also GEMMs only.

## 6 Memory

Every placement above compares shape prices with one number, the planner
budget $\mathcal B$. The [memory rule](memory-model.md#budget) owns it: how it
follows from the card total and the bytes outside the XLA pool, and how a deck's
`memory_per_device_gb` overrides it. Streamed loops take the fixed tile
`runtime.tiles.TILE_BYTES` instead, so their results do not depend on
$\mathcal B$. A stage priced over $\mathcal B$ warns and runs; no planner refuses
on a price.

**LU chunks.** cuSOLVERMp's `getrs` workspace grows with the right-hand-side
width far past the right-hand side itself, so a fused `solve_lu` runs its
right-hand sides in column chunks: the widest divisor of the local block count
whose workspace fits the cap posted for that shape (`Plan.chunk_room`,
`lrx_lu_getrs_room`; 2 GiB without one), agreed over the grid. The response
bank posts what the ledger's room leaves past getrf, the pivots and one block
column, and prices the dispatch by the native size query at that cap.

## 7 Determinism and round-off

**Every rank decides alike.** Each route decision on this page reads only
shapes, the deck and $\mathcal B$, which is the minimum over processes. No
decision reads free memory or a compiled size, so no two ranks can enter
different collectives (INVARIANTS 21).

**Across routes, results move at round-off.** Changing the route changes the
summation order:

- route (c) against the whole mesh, and the sector q-local rounds against the
  staged face rounds: CrI3 6×6 P4 max $|\Delta E_{\rm QP}|$ 0.001 µeV, Fe 4³
  0.060 µeV (claim 3997);
- `linalg = local` against `linalg = distributed`: the block-cyclic solve sums
  in a grid-dependent order, so the two agree to $\kappa\varepsilon$, not
  bitwise ([the deck dial](../services/distrib_la/backends.md#the-deck-dial));
- a GEMM stage width changes how many parents share one exchange, and moves no
  number.

The charge ζ factor's rank-truncating eigh runs on the face like the others
(`isdf.core._factor_c_q_face`, checked on the kept columns). Its retained rank
can then depend on the grid, which GN-PPM amplifies, but only for an eigenvalue
within rounding of the cut; that trade was accepted on 2026-10-19 for the
large-N_μ face pipeline (the replicated factor capped N_μ at what one device holds).

## 8 Portability {#portability}

The platform is the device vendor, read from the JAX client by
`lxkit.device_vendor` (`services/lxkit/src/lxkit/gate.py:143`): `cpu`, `cuda`,
`rocm`, or the device's own string. `device.platform` alone is `gpu` for every
GPU vendor and is never used. XLA is the reference path on every platform; a
vendor route stays only where it is at least 2× faster on a production stage or
decisive on memory, and it is gated against XLA on the same device
([decisions § XLA reference](decisions.md#xla-reference)).

| operation | CUDA | CPU | ROCm and others |
|---|---|---|---|
| eigh, whole matrices (route (c), `linalg = local`) | `jnp.linalg.eigh` (cuSolverDn) | `jnp.linalg.eigh` (LAPACK) | `jnp.linalg.eigh` |
| eigh, capacity route | cuSOLVERMp `syevd` | ScaLAPACK `pzheevd` | ROCm: ELPA (`elpa`); others: none: `linalg = local` runs route (c) and refuses (`GATE eigh_capacity_route`) only at a stack that needs the whole mesh; `linalg = distributed` refuses at plan time |
| LU solve, `linalg = distributed` | cuSOLVERMp batched `getrf`/`getrs` | ScaLAPACK `pXgetrf`/`pXgetrs` | ROCm: `one_device` within the caller's room, otherwise partial-pivot `native2d`; others refuse |
| LU solve, `linalg = local` | `jax.scipy.linalg` LU per q | same | same |
| distributed GEMM | `panel_matmul` (XLA; local GEMMs on cuBLAS) | `panel_matmul` (XLA) | `panel_matmul` (XLA) |
| inverse root | Newton–Schulz on `panel_matmul` | same | same |
| k-convolution | nvidia-mathdx kernels; XLA where mathdx cannot hold the grid | FFTW3-ABI host plans | XLA (`jnp.fft`) |

The k-convolution router (`ffi.fft.kconv_backend`, `src/ffi/fft.py:270`) picks
its row from the vendor and the k grid alone
([k-convolution § router](kconv.md#router)). Only `linalg = local` runs on ROCm,
and no ROCm run has been made.

## 9 Which stage takes which plan {#stage-plans}

`linalg = local | distributed` is the one deck key for the layout of every
dense solve (`resolve_linalg`, `src/gw/gw_config.py:832`). `local` keeps whole
per-q matrices, scheduled q-parallel over the devices; it is mesh-invariant and
is the numerical control. `distributed` factors one matrix over the whole mesh;
it is the only plan whose factorization memory divides by $P$. The resolved
fields are tabulated in [the deck dial](../services/distrib_la/backends.md#the-deck-dial).
With $\mu$ the padded centroid count and $Q$ the stage's q extent:

| stage | `linalg = local` | `linalg = distributed` |
|---|---|---|
| ζ `C_q` build | `P(None,'x','y')`, $sQ\mu^2/P$ | same |
| ζ charge factor (`rank_truncate`) | checked eigh on the face, B face-tiled, $sQ\mu^2/P$ | same |
| ζ back-solve, per G tile | charge: ζ = B(BᴴZ), two face GEMMs; currents: whole-tile factor on its q owner, $s\lceil Q/P\rceil\mu^2$ per device; only the right-hand side moves | same |
| ζ transverse factor (ridge LU) | whole-tile local LU once per q and channel, applied per G tile ([the solve seam](zeta_fit_mubatch.md#the-solve-seam)) | same |
| W Dyson solve (`gw.w_isdf.solve_w`) | per-q dense LU, $\lceil Q/P\rceil$ whole $(\mu,\mu)$ tiles per device; the distributed plan when they do not fit the budget ([memory model § routes](memory-model.md#routes)) | `plan('solve_lu', backend='distributed').batched`, $sQ\mu^2/P$; the μ axes never leave the face |
| W ladder resolvent (`bse.w_ladder`, `screening_diagrams = w_bse`) | one code path for both layouts; no whole-$\mu^2$ object per device | same |
| eigensolves (htransform `fH_q`, `vq_interp` `C_q`, QSGW $H_k$) | route (c): one whole matrix per device | the capacity route: one matrix over the mesh |
| tangential constructor | q-local rounds, else face rounds with each eigh stack on route (c) or the mesh by `place()` | same ([bispinor sectors §4](bispinor_tangential_w.md#sector-route)) |
| BSE restart load, matvec, W densify | face tiles through SlabIO and `shard_map`, $s\,n_k\mu^2/P$ | same |

The density-resolvent probe width defaults to an automatic bounded tile
(`ladder_probe_chunk = 0`). The common 1 GiB scaling policy proposes a width;
the shared seed, GMRES, snapshot, moment and deflation programs are compiled
at that width and checked with the memory owner against all ranks' available
run room. Future response wedges and deflation vectors are included. An
over-budget automatic choice measures the minimum mesh-`y` width and checks
one smaller proposal, falling back to that measured minimum if necessary.
At most three shapes are compiled; a fitting initial proposal needs only one.
The final short block is zero padded to the same width, so every q and
frequency shares the programs. An explicit positive width remains honored and priced. A fixed
Krylov or result footprint that exceeds the room still receives the memory
owner's capacity warning; smaller probe blocks cannot cure that floor.

**Where the ζ factor saturates.** The charge factor's only parallel axis is q,
so every rank past $Q$ idles for the whole factor stage, and the run says so
when $P > Q$.

**What does not divide by $P$.**
- `bse/vq_interp` (the `exciton_bands` and `kgrid_fine` paths) keeps `Fch`, the
  $(Q, \mu, n_G)$ long-range form factors, as a host array on every process; with
  `run_diagnostics`, `S` and `V_SRc` add two $(Q,\mu,\mu)$ host mirrors per
  process.
- The BSE ψ and `M` stacks are sharded on one mesh axis, so they divide by $p$
  while `W_q` divides by $P$.

**Thresholds.** `LORRAX_ZETA_QPARALLEL` overrides the $5\cdot10^9$
q-parallel threshold of the transverse LU; `LORRAX_COLLECTIVE_CHUNK_MB` (default 128)
bounds one emitted collective of the distributed W Dyson build. Spellings and
grammar are in [the registry](../reference/env_vars.md). The launcher owns the
CPU transport ([collective transports](../environment/transports.md)).

## 10 Worked example: CrI3 24×24 at P64

The bispinor QSGW deck of claim 4083: P = 64 on 8×8 (16 nodes of A100-80GB),
`memory_per_device_gb = 72` so $\mathcal B = 72.0$ GB, `linalg = local`,
$n_q = 61$ parents, charge basis $n_C = 3328$, current basis $n_T = 1728$.

**A small solve stays whole.** One charge-basis matrix is
$s\,3328^2 = 177$ MB. With $\lceil 61/64\rceil = 1$ parent per device, every
per-q solve of that size runs whole on its device, and 3 of the 64 devices
idle.

**A large pencil cannot.** The TT sector's reduction pencil at its conservative
side $R = 32000$ is $sR^2 = 16.4$ GB per matrix and is held several times over,
so one whole TT parent per device would need 155.8 GB against 72.0 (CT 212.7, CC
71.1). The sector constructor therefore runs on the face, one round of all 61
parents ([bispinor sectors §8](bispinor_tangential_w.md#sector-byte-budget)).

**Its eighs still run whole.** The largest stack is the TT reduced eigh,
$m = 20480$. On the mesh it would hold $s\,m^2/P = 105$ MB per matrix per
device and run 61 sequential distributed solves. On route (c) each device holds
one whole matrix, about $8 m^2 s = 53.7$ GB (route (c)'s program), beside a 16.4 GB boundary:
70.1 GB before the held panels, inside 72.0. All eight stacks of the round take
route (c) (claim 4083). The gain is the concurrency: on the same deck, CT with
route-(c) eighs took 155.7 s at map 0 against 1251.5 s on the whole-mesh scan
(claim 3706, main 56a24169c).

**The GEMMs stay distributed.** The reduction's products are face GEMMs on
`panel_matmul`, in stages of 4 (TT and CT) and 16 (CC) parents, the widest
halving of 61 whose program fits beside the stacks. At these shapes they run at
9.2–12.4 TF/s per A100 (claim 3425).

**The inverse roots are one step.** The paired metric's Newton–Schulz
correction leaves $\max\|ZAZ - I\|_F/\sqrt R$ at $8.2$–$8.9\cdot10^{-17}$ (claim
4083).
