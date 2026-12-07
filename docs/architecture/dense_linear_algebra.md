# Dense solves and GEMMs on P devices

Every GW and BSE stage ends in dense linear algebra on matrices whose side is
the centroid count $N_\mu$ or a pencil/band width: W Dyson solves, ζ factors,
eigensolves of htransform/QSGW/tangential constructors, and distributed GEMMs.
This page defines where each operation runs on a square $P = p \times p$ mesh,
its layouts and explicit exchanges, SUMMA products, eigh routes, CholQR2,
Newton–Schulz inverse roots, 3-leg portability, per-stage plans, and a worked
CrI₃ 24×24 P64 example. Caller APIs are in
[`distrib_la`'s API](../services/distrib_la/api.md); backend resolution is in
[its backends page](../services/distrib_la/backends.md). Source state: `b1dbb0503`.

## What lives here & when to reuse it

| Task | Function / class | Module | Mesh sharding contract | Complexity / caveats |
|---|---|---|---|---|
| Local-batch vs whole-mesh routing | `distrib_la.decide_route`, `analytic_op_bytes` | `distrib_la.plan` | Pure shape/room arithmetic on `(op, nb, n, dtype, mesh, room)` | Zero throwaway compiles; enforces HBM wall + 2-D utilization/comm crossover across CUDA/ROCm/CPU |
| Distributed face GEMM (2-D SUMMA) | `distrib_la.panel_matmul`, `cuda_lhs_jit` | `distrib_la._panel_matmul` | `P(None,'x','y')` on square `p×p` mesh | Panels $\le K/p$ within `panel_bytes`; supports `bounds`, `weights`, `partner`, `transa`/`transb`; auto CUDA LHS |
| Resident-factor Gram (`b diag(w) c†`) | `distrib_la.batch_gram` | `distrib_la._panel_matmul` | Resident batch `P(('x','y'),None,...)` → face `P(None,'x','y')` | Zero factor exchange; uses zero-sync device active-range kernel on GPU |
| Flattened-mesh projection & Gram | `distrib_la.project_out`, `column_norms`, `replicated_gram` | `distrib_la._column_panels` | Column face `P(None,None,flat)`; row slab `P(flat,None)` | In-place column-panel MGS (`Y` donated); rank-ordered `ordered_psum` Gram |
| Face ↔ batch / slab reshards & reindexing | `_face_to_batch`, `_face_to_batch_pair`, `reshard_rounds_call`, `_reindex_sharded_axis` | `distrib_la._batch_reshard`, `common.staged_reshard` | `P(None,'x','y')` ↔ `P(('x','y'),None,None)` or `P(None,('x','y'),None)` | Single `all_to_all` over `('x','y')` each way; 1-stage software-pipelined `lax.scan` for multi-round stacks |
| Tall-skinny QR & low-rank subspace eigh | `chol_qr2`, `batched_chol_qr2`, `distributed_chol_qr2`, `batched_gram_right_svd`, `batched_hermitian_subspace_eigh` | `distrib_la.chol_qr` | Local `(..., m, n)` or `shard_map` row blocks | Two-pass CholQR2 with automatic Householder/TSQR fallback; $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$ |
| Inverse square root of near-identity metric | `_metric_inverse_root` | `gw.tangential_reduction` | Face `P(None,'x','y')` | Coupled Newton–Schulz (3 `panel_matmul`s/step); static trip count from $\lVert I - A\rVert_\infty < 1$ |
| Deck layout resolution | `resolve_linalg` → `LinalgResolution` | `gw.gw_config` | `linalg = local \| distributed \| auto` | Single deck key governing every dense-solve stage |

## Symbols

| symbol | meaning |
|---|---|
| $P = p \times p$ | devices on the square mesh, axes `x` and `y` |
| $n$ | side of one matrix (padded centroid count, pencil side, or band count) |
| $B$, $B_p = \lceil B/P\rceil P$ | matrices in a stack (and padded to $P$) |
| $s = 16$ B | one `complex128` element |
| $\mathcal B$ | planner budget per device ([memory model](memory-model.md#budget)) |

## 1 Sizes and the square mesh

One $n \times n$ complex matrix holds $s n^2$ bytes ($s n^2/P$ per rank on the
face vs $s n^2$ held whole). A stack of $B$ matrices holds $s B n^2 / P$ bytes
per rank in either face or batch layout. Work scales differently: whole-mesh
distributed solves walk $B$ matrices sequentially while paying fixed collective
latency per solve, whereas holding $\lceil B/P\rceil$ whole matrices per device
runs $P$ independent solves concurrently with zero intra-solve communication
([capacity route](../services/distrib_la/backends.md#capacity-route)).

LORRAX runs square meshes ($P_x = P_y = p$; [decisions](decisions.md)). On a
square mesh, a face tile's transpose sits at the mirrored grid coordinate
`(y, x)` (one `ppermute` + local transpose, never a distributed transpose), and
every block-cyclic eigensolver's square-grid invariant holds automatically.

## 2 Layouts and the moves between them

| layout | `PartitionSpec` | per device | used for |
|---|---|---|---|
| face | `P(None,'x','y')` | $(B, n/p, n/p)$ | all large $O(N_\mu^2)$ objects at rest; SUMMA GEMM, distributed eigh/LU |
| slab | `P(None,('x','y'),None)` | $(B, n/P, n)$ (whole rows) | column/row selections and joins between two exchanges |
| batch | `P(('x','y'),None,None)` | $B_p/P$ whole matrices | rank-local solves (route (c)); resident factors |
| local | replicated or whole per-$q$ tiles | whole matrices | `linalg = local` small solves |

Face, slab, and batch hold the same $s B n^2 / P$ bytes per rank. All moves
between them are explicit `shard_map` collectives so every byte crosses the
network once and GSPMD never inserts replicate-then-partition copies:

- **Face ↔ batch (`distrib_la._batch_reshard`):** `_face_to_batch` and
  `_batch_to_face` perform **one** volume-preserving `all_to_all` over
  `('x', 'y')` each way ($\approx s B_p n^2 / P$ bytes/rank per direction).
  For `solve_lu`, `_face_to_batch_pair` fuses `A` and `B` along column axis 2
  into one `all_to_all`. Multi-round stacks (`reshard_rounds_call`,
  `rounds >= 2`, `shifted=False`) run a 1-stage software-pipelined `lax.scan`
  inside one outer `shard_map` overlapping next-slice fetch and previous-slice
  writeback with local compute.
- **Face ↔ slab:** one `all_to_all` over `'y'` splits $n/p$ rows into $p$
  blocks and joins the $p$ column blocks in global order.
- **Selections and concatenations (`common.staged_reshard._reindex_sharded_axis`):**
  joins local tiles, moves to slab in one `all_to_all`, applies static local
  block-major reindexing (`_block_major_order`), and returns to face in one
  `all_to_all`.
- **Placing panels (`gw.tangential_local.pack_panels`):** packs $S$ state
  panels `[B, n, r_s]` one at a time into row-major accumulators (purely local
  in batch layout; face→slab scatter + one slab→face move on the face), keeping
  compiled programs independent of $S$.
- **Tile-interleaved blocks (`gw.tangential_pencil`):** rank `(x, y)` holds the
  $x$-th/$y$-th $1/p$ of every logical block in block order, making block joins
  purely local and adjoints a single diagonal `ppermute`. An eigensolve sees
  $P A P^{\mathsf T}$, returning the exact spectrum with eigenvectors $P u$.

### What GSPMD emits {#what-gspmd-emits}

Global-view face programs (slices, concatenations, `a + a†`, masks) are
partitioned by GSPMD. Optimized HLO census at CrI₃ 24×24 P64 shapes (TT side
25856, $n_{TT}=4992$, stage width 4; CT joint side 17408, stage width 4;
claims 4121, 4133):

| program | optimized ops (2×2 / 4×4 / 8×8) | GSPMD collectives at 8×8 | GB/device at 8×8 (GSPMD vs explicit) |
|---|---|---|---|
| TT stage 1 (members) | 1989 / 1989 / 1989 | 16 | 0.61 vs 7.5 |
| TT stage 2 | 3612 / 3612 / 3537 | 16 | 0.29 vs 35.2 |
| TT stage 3 | 1964 / 1964 / 1964 | 6 | 0.0 vs 49.7 |
| TT stage 4 | 3621 / 3783 / 4199 | 31 | 0.38 vs 13.8 |
| CT pencil | 3583 / 3583 / 3587 | 1 | 0.0 vs 30.1 |

Remaining GSPMD collectives are small boundary permutes (finite-block transpose
0.6 GB, stage-2 eigenvector slice 0.29 GB, stage-4 pad 0.37 GB); `panel_matmul`
HLO size is flat across meshes (§3).

## 3 The distributed product: SUMMA and `batch_gram`

`distrib_la.panel_matmul` (`distrib_la/_panel_matmul.py`) computes
$C_q = A_q B_q$ for face stacks `(B, m, k)` and `(B, k, n)` on a square
$p \times p$ mesh as a batched 2-D SUMMA inside one `shard_map`:

- Panel $j$ takes local columns $[jw, (j+1)w)$ from every owner block
  ($k_\ell = k/p$): one `all_gather` of $A$ over `'y'` and one of $B$ over `'x'`
  deliver matching global columns $K^{(j)}$ for all $B$ matrices in one
  collective per panel, accumulating locally with no post-reduction:
  $$C_q[M_x, N_y] = \sum_{j=0}^{n_p-1} A_q[M_x, K^{(j)}]\,B_q[K^{(j)}, N_y]. \tag{D 1}$$
- Two panels are live (current + prefetched), bounded by
  $$s\,B\,2pw\,\Big(\frac{m}{p} + \frac{n}{p}\Big) \le \texttt{panel\_bytes}, \qquad pw \le k_\ell, \tag{D 2}$$
  so no rank ever holds a contraction-complete row or column ($n_p \ge p$).
  Flops/device are $8Bmnk/P$; communication is $O(sB(m+n)k/p)$/device.

### The panel loop {#the-panel-loop}

- **Zero-padded $K$ without copying:** the last panel clamps its window to
  $[k_\ell - w, k_\ell)$ and zeroes its $d = n_p w - k_\ell$ overlap columns in
  $A$ before the gather, so every panel has identical width $w$.
- **One mesh-invariant `lax.scan`:** prologue gathers panels 0 and 1 and
  multiplies panel 0 into a fresh output; `lax.scan` gathers $j+1$ and
  multiplies $j$; epilogue multiplies the last panel. The compiled HLO is
  identical for every $n_p \ge 4$ (every mesh from 4×4 up; eliminates unfused
  tail adds on CPU, cutting CT keep temps at 8×8 from 8.37 → 6.23 GB, claim
  4110).
- **Local panel kernels & accumulation:**
  - With `bounds`, local contractions run the zero-sync device-bounds kernel
    `lorrax_active_gemm_device` on both CUDA (DMMA f64) and ROCm (MFMA f64),
    and power-of-two JAX interval panels on CPU (zero dead-band flops).
  - Without `bounds` and with $n_p \ge 3$ on GPU, panels after the first
    accumulate in place (`beta=1`) via
    `lorrax_cublas_local_prepared_active_range_gemm` (compile-time bounds, zero
    host sync, avoiding XLA's extra output-tile add).
- **Options & overlap:** `weights` scales $A$ slices pre-gather; `partner=True`
  returns $\bar A\,\mathrm{diag}(w)\,\bar B$ from the same exchange;
  `transa`/`transb` use one diagonal `ppermute` + local transpose. On multi-GPU
  CUDA meshes ($p > 1$, $n_p > 1$), top-level `panel_matmul` and
  `gemm_plan(layout='face')` automatically enable XLA's latency-hiding
  scheduler (`cuda_lhs_compiler_options` / `cuda_lhs_jit`; face programs also
  use `gw.tangential_execution.FACE_COMPILER_OPTIONS`), overlapping prefetched
  gathers with local GEMMs; ROCm keeps LHS off to avoid RCCL async-collective
  deadlocks.
- `panel_matmul` is the sole distributed GEMM across all platforms (2.3–4.2×
  faster than retired cuBLASMp at CrI₃ 24×24 P64, 9.2–12.4 TF/s per A100).

**Resident batch Gram (`batch_gram`).** When factors of
$W_q = b_q\,\mathrm{diag}(w_q)\,c_q^\dagger$ already live in batch layout,
`distrib_la.batch_gram` contracts locally with the same active-range kernel
(fusing weights and `conj_b` on load) and exchanges only $W$ back to the face.

**Flattened mesh (`project_out`, `column_norms`, `replicated_gram`).** Column
faces `(q, R, n)` at `P(None,None,flat)` update in place via streamed local
column panels; row slabs at `P(flat,None)` form rank-ordered Grams
([API § flat mesh](../services/distrib_la/api.md#flat-mesh)).

## 4 The eigh routes {#eigh-routes}

A Hermitian face stack $(B, n, n)$ runs via one of two routes:

1. **Route (c), whole matrices per device (`ROUTE_BATCH_RESHARD`):** single
   `all_to_all` over `('x','y')` to batch layout, rank-local `eigh_local` on
   $\lceil B/P\rceil$ whole matrices per device (1-stage pipelined `lax.scan`
   when `rounds >= 2`), and inverse `all_to_all` back to face. Analytic price:
   `analytic_op_bytes` (`8 * n^2 * item` per local matrix + face output) plus
   `local_eigh_workspace` (`eigh_stack_bytes`).
2. **Capacity route, whole mesh (`ROUTE_BACKEND_BATCHED`):** cuSOLVERMp batched
   `syevd` (CUDA, async `infos[nq]`), ELPA 1-stage batched (ROCm), or ScaLAPACK
   batched `pzheevd`/`pdsyevd` (CPU, block-cyclic relabeled). Per device holds
   $s B n^2 / P$ vectors + one solve workspace. Required when one matrix does
   not fit a single device.

**Unified routing rule (`distrib_la.decide_route`).** Shared across CUDA, ROCm,
and CPU with zero hardcoded matrix dimensions, zero throwaway XLA compiles, and
zero cross-rank exchanges:

- **HBM capacity wall:** `analytic_op_bytes` prices local whole-matrix working
  sets (`8 n² s` for `eigh`, `(3 n² + 2 n·w) s` for `solve_lu`, `4 n² s` for
  `cholesky`/`matmul`).
- **2-D comm/utilization crossover (`_speed_prefers_distributed`):** compares
  local-batch utilization $u = B / (\lceil B/P\rceil P)$ against 2-D
  distributed efficiency $\eta_{\mathrm{mp}} = 0.55\,t/(t + 2500)$ with
  $t = n\,(s/16)^{2/3}/\sqrt{P}$.
  - When $B \ge P$ or $u \ge \eta_{\mathrm{mp}}$: chooses `local-batch` in the
    fewest rounds fitting `room`, falling back to `distributed-face` only when
    even 1 matrix/rank exceeds `room`.
  - When $B < P$ and $u < \eta_{\mathrm{mp}}$: chooses `distributed-face` if a
    whole-mesh provider is available and fits `room`.
- Every decision logs once into `Plan.routing_decisions()` and appears in
  `gwjax.out`'s `MEMORY & ROUTING PLAN` and `ROUTING SUMMARY` tables
  (`gw.production_report`). Under `linalg = local | auto`, `eigh_backend='auto'`
  pairs route (c) with the leg's capacity eigh (`resolve_eigh_capacity`,
  refusing via `GATE eigh_capacity_route` only if an overflowing stack hits a
  mesh with no distributed eigh).
- **Runtime admission & checks:** eager route-(c) calls admit their actual
  compiled executable + `local_eigh_workspace` against `lxkit.memory.room`
  (doubling rounds via `eigh_rounds` if over budget). Every distributed and
  route-(c) eigh deflates exact-zero rows and runs the 8-probe backward-error
  check ($64\,n\,\varepsilon$) with shifted/re-orthonormalized/gathered retries
  ([API § dense factorizations](../services/distrib_la/api.md#dense-factorizations)).

**Tall-skinny QR & low-rank subspace eigh (`distrib_la.chol_qr`).** Active
subspaces (`plan_subspace().qr`), tangential response pencils
(`gw.response_pencil`), tangential direction selection, htransform
(`bandstructure.fh_interp`), and Galerkin-Ritz pseudobands
(`solvers.pseudobands_v2`) share `chol_qr2` / `batched_chol_qr2` (two-pass
CholQR2 with automatic Householder QR fallback, $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$),
`distributed_chol_qr2` (with synchronous TSQR fallback),
`batched_gram_right_svd`, and `batched_hermitian_subspace_eigh`.

## 5 Inverse roots: Newton–Schulz

For a Hermitian metric $A$ close to $I$ ($d = \lVert I - A\rVert_\infty < 1$),
`gw.tangential_reduction._metric_inverse_root` computes $Z = A^{-1/2}$ via
coupled Newton–Schulz on face `panel_matmul` (3 GEMMs/step, no eigensolve):

$$T = \tfrac12(3I - ZY), \qquad Y \leftarrow YT, \qquad Z \leftarrow TZ, \qquad Y_0 = A,\ Z_0 = I, \tag{D 5}$$

with static iteration count $\lceil \log_2(\ln \varepsilon_t / \ln d)\rceil$
(no on-device convergence sync; 1 iteration for paired tangential sector
metrics). The checked eigh retry chain uses the companion Newton–Schulz polar
iteration to re-orthonormalize shifted vectors.

## 6 Memory

Every placement compares against the agreed planner budget $\mathcal B$
([memory model](memory-model.md#budget)); streamed loops use fixed
`runtime.tiles.TILE_BYTES`. Over-budget stages warn and proceed.

**cuSOLVERMp LU chunking & layout.** `solve_lu` runs RHS columns in chunks
bounded by `Plan.chunk_room` (`lrx_lu_getrs_room`, default 2 GiB) and switches
from one-tile-per-rank to relabeled block-cyclic (`Plan.lu_one_tile`) whenever
one-tile workspace exceeds room (or on any $\ge 4\times 4$ square mesh past
tile 256). `lu_workspace_query` prices the dispatch to ~0.01 GB.

## 7 Determinism and round-off

- **Rank-uniform decisions:** routing depends only on shapes, deck keys, and
  min-agreed $\mathcal B$—never live free memory—so no two ranks diverge into
  different collectives.
- **Route parity:** switching route (c) ↔ whole mesh or `linalg = local` ↔
  `distributed` changes summation order only, agreeing to round-off
  ($\kappa\varepsilon$; CrI₃ 6×6 P4 max $|\Delta E_{\rm QP}| = 0.001\ \mu\text{eV}$,
  Fe 4³ $0.060\ \mu\text{eV}$, claim 3997).
- The charge ζ factor runs checked face eigh (`isdf.core._factor_c_q_face`);
  retained rank can differ across grids only if an eigenvalue sits within
  rounding of `zeta_rcond`.

## 8 Portability {#portability}

Platform legs come from `lxkit.device_vendor` (`cuda` → `CUDA`, `rocm` → `ROCM`,
`cpu` → `cpu`; never raw `device.platform`). XLA is the universal reference
against which every native leg is gated ([decisions § XLA reference](decisions.md#xla-reference)).
All three legs (CUDA on Perlmutter, ROCm on Frontier MI250X up to 144 GCDs,
and CPU on Frontera/Perlmutter) run full `linalg = local | auto | distributed`.

| operation | CUDA | ROCm (MI250X) | CPU | other vendors |
|---|---|---|---|---|
| `eigh`, local / route (c) | `jnp.linalg.eigh` (cuSOLVERDn) | `eigh_local`: Householder reflector (complex) + `lorrax_rocsolver_batched_eigh` in window, else `jnp.linalg.eigh` (+ Jacobi retry) | `jnp.linalg.eigh` (LAPACK) | `jnp.linalg.eigh` |
| `eigh`, capacity route | cuSOLVERMp batched `syevd` (async `infos`) | ELPA 1-stage batched (`lorrax_elpa_batched_eigh`) | ScaLAPACK batched `pzheevd`/`pdsyevd` (block-cyclic relabeled) | none (`auto` refuses `GATE eigh_capacity_route` only on overflow) |
| `solve_lu`, `linalg = distributed` | cuSOLVERMp batched `getrf`/`getrs` (`_solve_lu_rm` for `nq > 1`) | `one_device` within room, else `native2d` partial-pivot LU | ScaLAPACK batched `pXgetrf`/`pXgetrs` | refuse |
| `solve_lu`, local / route (c) | `jnp.linalg.solve` | `solve_local` (`lorrax_rocsolver_lu_solve` above $2^{31}$ B span, else `jnp.linalg.solve`) | `jnp.linalg.solve` | `jnp.linalg.solve` |
| distributed GEMM & active-range | `panel_matmul` (XLA SUMMA + CUDA LHS) + NVRTC DMMA `lorrax_active_gemm_device` | `panel_matmul` (XLA SUMMA, LHS off) + hipRTC MFMA `lorrax_active_gemm_device` | `panel_matmul` (XLA SUMMA) + JAX interval panels | `panel_matmul` + JAX interval panels |
| active subspace | `active_devsize` (NVRTC, zero sync) + `_capacity_eigh` | `active_devsize` (hipRTC, zero sync) + reflected `_capacity_eigh` | `CpuSubspacePlan` (`pure_callback`) | `XlaSubspacePlan` |
| inverse root | Newton–Schulz on `panel_matmul` | same | same | same |
| k-convolution (`ffi.fft`) | nvidia-mathdx (`mathdx`), XLA fallback outside shared-mem limit | hipRTC `kdft` ($O(N\log N)$ on verified grids), XLA fallback outside | FFTW3-ABI host plans (`plan`) | XLA (`jnp.fft`) |

## 9 Which stage takes which plan {#stage-plans}

`gw.gw_config.resolve_linalg` interprets `linalg = local | distributed | auto`
once ([the deck dial](../services/distrib_la/backends.md#the-deck-dial)). With
$\mu$ the padded centroid count and $Q$ the stage's $q$ extent:

| stage | `linalg = local` | `linalg = auto` | `linalg = distributed` |
|---|---|---|---|
| ζ `C_q` build | `P(None,'x','y')`, $sQ\mu^2/P$ | same | same |
| ζ charge factor (`rank_truncate`) | checked face eigh (`isdf.core._factor_c_q_face`), $sQ\mu^2/P$ | same | same |
| ζ back-solve, per $G$ tile | charge: two face GEMMs $B(B^\dagger Z)$; currents: whole-tile factor on $q$ owner, $s\lceil Q/P\rceil\mu^2$ | same | same |
| ζ transverse factor (ridge LU) | whole-tile local LU once per $q$ and channel ([solve seam](zeta_fit_mubatch.md#the-solve-seam)) | same | same |
| W Dyson solve (`gw.w_isdf.solve_w`) | per-$q$ local LU ($\lceil Q/P\rceil$ tiles/rank); whole-mesh when over budget | `decide_route` per stage (opens vendor context only if routed distributed) | `plan('solve_lu', backend='distributed').batched`, $sQ\mu^2/P$ on face |
| W ladder resolvent (`bse.w_ladder`) | face-sharded probe chunks (auto `ladder_probe_chunk = 0`, 1 GiB policy, $\le 3$ compiles) | same | same |
| eigensolves (`htransform`, `vq_interp`, QSGW $H_k$) | route (c): whole matrices per rank | `decide_route` (route (c) or capacity mesh) | capacity route: whole mesh |
| tangential constructor | $q$-local rounds, else face rounds with each eigh stack routed by `place()` / `decide_route` | same | same ([bispinor sectors §4](bispinor_tangential_w.md#sector-route)) |
| BSE restart load, matvec, W densify | face tiles via SlabIO & `shard_map`, $s n_k \mu^2 / P$ | same | same |

- **Where the charge ζ factor saturates:** $q$ is the parallel axis on route (c),
  so ranks past $Q$ idle when $P > Q$.
- **What does not divide by $P$:** `bse.vq_interp` keeps `Fch` $(Q,\mu,n_G)$ on
  host per process (plus `S` and `V_SRc` under `run_diagnostics`); BSE $\psi$
  and `M` shard on one mesh axis ($\propto 1/p$) while `W_q` divides by $P$.
- **Collective cap:** `LORRAX_COLLECTIVE_CHUNK_MB` (default `128`;
  [env registry](../reference/env_vars.md)) bounds single emitted collective
  payloads in ζ-fit, distributed W Dyson builds, and $V_q$ G-panels.

## 10 Worked example: CrI₃ 24×24 at P64

Bispinor QSGW deck (claim 4083): $P = 64$ ($8\times 8$, 16 A100-80GB nodes),
`memory_per_device_gb = 72` ($\mathcal B = 72.0$ GB), `linalg = local`,
$n_q = 61$ parents, $n_C = 3328$, $n_T = 1728$:

- **Small solves stay whole:** one charge matrix is $177$ MB; with
  $\lceil 61/64\rceil = 1$ parent/device, all per-$q$ solves run whole on their
  owning GPU.
- **Large pencils run on the face:** TT reduction pencil ($R = 32000$,
  $sR^2 = 16.4$ GB) needs 155.8 GB whole vs 72.0 GB (CT 212.7 GB), so the
  sector constructor runs in face rounds of all 61 parents
  ([bispinor sectors §8](bispinor_tangential_w.md#sector-byte-budget)).
- **Reduced eighs still take route (c):** largest stack is TT reduced eigh
  ($m = 20480$): 1 whole matrix/rank needs $\approx 8 m^2 s = 53.7$ GB beside a
  16.4 GB boundary (70.1 GB $<$ 72.0 GB). All 8 stacks take route (c) (CT
  map-0 wall: 155.7 s vs 1251.5 s on whole-mesh scan).
- **GEMMs stay on `panel_matmul`:** face stages of 4 (TT/CT) and 16 (CC)
  parents run at 9.2–12.4 TF/s per A100.
- **Inverse roots take 1 step:** paired metric Newton–Schulz achieves
  $\max\lVert ZAZ - I\rVert_F / \sqrt{R} = 8.2\text{--}8.9\times 10^{-17}$.
