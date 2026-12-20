# Dense solves and GEMMs on P devices

Every GW and BSE stage ends in dense linear algebra on matrices of side $N_\mu$
or pencil/band width: W Dyson solves, ζ factors, eigensolves of htransform /
QSGW / tangential constructors, and distributed GEMMs. This page defines where
each operation runs on a square $P = p \times p$ mesh, layouts and explicit
exchanges, SUMMA products, eigh routes, CholQR2, Newton–Schulz inverse roots,
donation & LU block sizing, 3-leg portability, and per-stage plans. Caller APIs:
[`distrib_la` API](../services/distrib_la/api.md); backend resolution:
[backends](../services/distrib_la/backends.md).

## What lives here & when to reuse it

| Task | Function / class | Module | Mesh sharding contract | Notes |
|---|---|---|---|---|
| Local-batch vs whole-mesh routing | `decide_route`, `analytic_op_bytes` | `distrib_la.plan` | Pure shape/room arithmetic on `(op, nb, n, dtype, mesh, room)` | Zero throwaway compiles; enforces HBM wall + 2-D crossover across CUDA/ROCm/CPU |
| Distributed face GEMM (2-D SUMMA) | `panel_matmul`, `cuda_lhs_jit` | `distrib_la._panel_matmul` | `P(None,'x','y')` on square `p×p` mesh | Panels $\le K/p$ within `panel_bytes`; `bounds`, `weights`, `partner`, `transa`/`transb`, auto CUDA LHS |
| Resident-factor Gram (`b diag(w) c†`) | `batch_gram` | `distrib_la._panel_matmul` | Batch `P(('x','y'),None,...)` → face `P(None,'x','y')` | Zero factor exchange; device active-range kernel on GPU |
| Flattened-mesh projection & Gram | `project_out`, `column_norms`, `replicated_gram` | `distrib_la._column_panels` | Column face `P(None,None,flat)`; row slab `P(flat,None)` | In-place column-panel MGS (`Y` donated); `ordered_psum` Gram |
| Face ↔ batch / slab reshards | `_face_to_batch`, `_face_to_batch_pair`, `reshard_rounds_call`, `_reindex_sharded_axis` | `distrib_la._batch_reshard`, `common.staged_reshard` | `P(None,'x','y')` ↔ `P(('x','y'),None,None)` or `P(None,('x','y'),None)` | Single `all_to_all` each way; 1-stage pipelined `lax.scan` for multi-round stacks |
| Tall-skinny QR & low-rank subspace eigh | `chol_qr2`, `batched_chol_qr2`, `distributed_chol_qr2`, `face_chol_qr2`, `batched_gram_right_svd`, `batched_hermitian_subspace_eigh` | `distrib_la.chol_qr` | Local `(..., m, n)`, row blocks, or 2-D face `P(None,'x','y')` | Two-pass CholQR2 + Shifted-CholQR3 ($\kappa \le 10^{12}$) with Householder/TSQR/rank-0 `eigh` fallback; $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$ |
| Inverse square root of near-identity metric | `_metric_inverse_root` | `gw.tangential_reduction` | Face `P(None,'x','y')` | Coupled Newton–Schulz (3 `panel_matmul`s/step); static trip count |
| Deck layout resolution | `resolve_linalg` → `LinalgResolution` | `gw.gw_config` | `linalg = local \| distributed \| auto` | Single deck key governing every dense-solve stage |

## Symbols

$P = p \times p$ devices (`x`, `y`); $n$ padded matrix side; $B$ batch size
($B_p = \lceil B/P\rceil P$); $s = 16$ B (`complex128`); $\mathcal B$ per-device
budget ([memory model](memory-model.md#budget)).

## 1 Sizes and the square mesh

One $n \times n$ complex matrix holds $s n^2$ bytes ($s n^2/P$ per rank on the
face vs $s n^2$ whole). Whole-mesh distributed solves walk $B$ matrices
sequentially paying collective latency per solve, whereas holding $\lceil B/P\rceil$
whole matrices per device runs $P$ independent solves concurrently with zero
intra-solve communication ([capacity route](../services/distrib_la/backends.md#capacity-route)).
Square meshes ($P_x = P_y = p$; [decisions](decisions.md)) place every tile's
transpose at `(y, x)` (one `ppermute` + local transpose) and satisfy block-cyclic
eigensolver invariants automatically.

## 2 Layouts and the moves between them

| layout | `PartitionSpec` | per device | used for |
|---|---|---|---|
| face | `P(None,'x','y')` | $(B, n/p, n/p)$ | large $O(N_\mu^2)$ objects at rest; SUMMA GEMM, distributed eigh/LU/potrf |
| slab | `P(None,('x','y'),None)` | $(B, n/P, n)$ | column/row selections and joins between two exchanges |
| batch | `P(('x','y'),None,None)` | $B_p/P$ whole matrices | rank-local solves (route (c)); resident factors |
| local | replicated or whole per-$q$ tiles | whole matrices | `linalg = local` small solves |

All layout transitions are explicit `shard_map` collectives so GSPMD never
replicates to partition:
- **Face ↔ batch (`distrib_la._batch_reshard`):** single `all_to_all` over
  `('x','y')` each way (`_face_to_batch_pair` fuses `A` and `B` along axis 2 for
  `solve_lu`; `reshard_rounds_call` pipelines `rounds >= 2` in a 1-stage `lax.scan`).
- **Face ↔ slab & reindexing (`common.staged_reshard`):** one `all_to_all` over
  `'y'`, static block-major local reindexing, and one inverse `all_to_all`.
- **Panel packing & tile-interleaved blocks:** `pack_panels` keeps programs
  independent of state count $S$; `gw.tangential_pencil` interleaves block
  shards so block joins are local and adjoints take one diagonal `ppermute`.

### What GSPMD emits {#what-gspmd-emits}

Global-view face ops (slices, `a + a†`, masks) are partitioned by GSPMD;
HLO op counts stay flat across `2×2`, `4×4`, and `8×8` meshes, and residual
GSPMD collectives remain small boundary permutes (`< 0.6 GB/dev` vs `14–50 GB`
explicit exchanges on 8×8 bispinor pencils).

## 3 The distributed product: SUMMA and `batch_gram`

`distrib_la.panel_matmul` computes $C_q = A_q B_q$ on face stacks `(B, m, k)`
and `(B, k, n)` as a batched 2-D SUMMA inside one `shard_map`:

$$C_q[M_x, N_y] = \sum_{j=0}^{n_p-1} A_q[M_x, K^{(j)}]\,B_q[K^{(j)}, N_y], \qquad
s\,B\,2pw\,\Big(\frac{m}{p} + \frac{n}{p}\Big) \le \texttt{panel\_bytes},\quad pw \le k_\ell. \tag{D 1--D 2}$$

Flops/device are $8Bmnk/P$; communication is $O(sB(m+n)k/p)$/device.

### The panel loop {#the-panel-loop}

- **Zero-padded $K$, `K_TARGET = 512` skinny panels, & mesh-invariant `lax.scan`:**
  the final panel clamps to $[k_\ell - w, k_\ell)$ and zeros overlap columns in
  $A$ before gather; prologue gathers 0 & 1, `lax.scan` overlaps gather $j+1$
  with multiply $j$, and epilogue multiplies the last panel (identical HLO for
  all $n_p \ge 4$). Eager face `matmul` sizes `panel_bytes` via
  `_panel_budget_bytes` (`distrib_la.matmul`): one output face tile, floored for
  skinny outputs by a geometry-aware `K_TARGET = 512` contraction-column budget
  capped by `a_tile + b_tile` and a power-of-2 bucketed `lxkit.memory.room_cap_bytes`
  in `{64 MiB .. 2 GiB}`.
- **Local panel kernels:** `bounds` dispatches zero-sync device-bounds
  `lorrax_active_gemm_device` (CUDA DMMA / ROCm MFMA, supporting `conj_b=True`)
  or power-of-two CPU interval panels; unbounded GPU stacks with $n_p \ge 3$
  accumulate in place (`beta=1`) via `lorrax_cublas_local_prepared_active_range_gemm`.
- **Overlap & options:** `weights`, `partner=True`, and `transa`/`transb`
  (single diagonal `ppermute`). On multi-GPU CUDA ($p > 1$, $n_p > 1$),
  `panel_matmul` and `gemm_plan(layout='face')` enable `cuda_lhs_jit`; ROCm
  keeps LHS off to prevent RCCL async-collective deadlocks.
- **`batch_gram` & flat mesh:** `batch_gram` contracts resident batch factors
  locally and exchanges only $W$ to face; `project_out`, `column_norms`, and
  `replicated_gram` operate on flattened column faces / row slabs
  ([API § flat mesh](../services/distrib_la/api.md#flat-mesh)).

## 4 The eigh, LU & Cholesky routes {#eigh-routes}

A Hermitian or general face stack $(B, n, n)$ runs via:
1. **Route (c), whole matrices per device (`ROUTE_BATCH_RESHARD`):** `all_to_all`
   to batch layout, rank-local `eigh_local`/`solve_local` (pipelined `lax.scan`
   for `rounds >= 2`), and inverse `all_to_all`.
2. **Capacity route, whole mesh (`ROUTE_BACKEND_BATCHED`):** cuSOLVERMp batched
   `syevd` / `getrf+getrs` / `potrf+potrs` (CUDA), ELPA 1-stage batched `eigh` /
   `native2d` LU & Cholesky (ROCm), or ScaLAPACK (CPU).

**Unified routing (`distrib_la.decide_route`):** compares `analytic_op_bytes`
(`8 n² s` eigh, `(3 n² + 2 n w) s` LU, `4 n² s` Cholesky/matmul) against `room`,
and compares batch utilization $u = B/(\lceil B/P\rceil P)$ against the op-,
backend-, and interconnect-aware 2-D efficiency
$\eta_{\mathrm{mp}} = 1 / (1/\eta_0 + L_{\mathrm{bw}}/L + (L_{\mathrm{lat}}/L)^2)$
with $L = n\,f_{\mathrm{dt}}/\sqrt{P}$ ($f_{\mathrm{dt}} = 1$ for `complex128`,
$0.5^{2/3}$ for real `eigh`, $0.5$ otherwise; single-node `P <= 4`, `n < 4096`
stays on `local-batch` when it fits `room`):
- $B \ge P$ or $u \ge \eta_{\mathrm{mp}}$: `local-batch` in fewest fitting rounds,
  else `distributed-face`.
- $B < P$ and $u < \eta_{\mathrm{mp}}$: `distributed-face` when available and
  fitting `room`.
- Eager route-(c) calls admit their compiled executable + `local_eigh_workspace`
  against `lxkit.memory.room` (doubling rounds if needed). Every dense `eigh`
  deflates exact-zero rows and runs the 8-probe backward-error check ($64 n\varepsilon$)
  with retries ([API](../services/distrib_la/api.md#dense-factorizations)).
- **Spectral-direction `real_rows` rule:** `real_rows` applies strictly to
  batch-layout stacks (`P(('x','y'),None,...)`); passing non-`None` `real_rows`
  on a `'face'` stack raises `ValueError`. Callers must guard with strict
  `face -> None` polarity (`None if is_face_stack(W) else real`; Rule 10E.1).

**Buffer donation, `mb = 988 < 1024`, & safety contracts (Waves 28C–30):**
- **Trace-safe donation (`donate=False` default) & aliasing guard:** `distrib_la.Plan`
  uses 3-stage eager buffer donation (`donate=False` default so traced callers
  never silently invalidate live inputs; explicit `A is B` aliasing guard prevents
  double-donating the same buffer). On CUDA cuSOLVERMp, native C++ donation +
  in-place square-tile transpose eliminates `d_A_col`/`d_B_col` copies (`eigh`:
  `6M → 4M`; Dyson LU: `5M + lu_ws → 3M + lu_ws`; `refine_face` Cholesky uses
  `donate=use_trans`).
- **Decoupled LU block cap (`_LU_BLOCK_MAX = 1020`, `mb = 988 < 1024`):**
  decouples relabeled `solve_lu` blocks from `syevd`'s `256` cap while staying
  strictly below cuSOLVERMp 0.9.1's `mb = 1024` workspace cliff (`2.15 GB` vs
  `12.94 GB`, lifting Dyson LU `2.44×` from `5.31 → 12.98 TF/s/GPU`). `solve_lu`
  chunks RHS columns to `Plan.chunk_room` (`lrx_lu_getrs_room`, default `2 GiB`),
  priced by `lu_workspace_query`.
- **ROCm `eigh` & symmetric NaN poisoning:** ROCm `eigh` enforces rank-`(0,0)`
  eigenvalue/vector consensus broadcast and finite guards, and all CUDA/ROCm
  `eigh` and `solve_lu` handlers reduce `bad = lax.pmax((infos != 0), axes) != 0`
  and NaN-poison **both** eigenvalues `W` and eigenvectors `Q` (or solution `X`)
  on any failure (ScaLAPACK calls `MPI_Allreduce` on `info` before returning).

**Tall-skinny QR & Newton–Schulz inverse roots:**
`chol_qr2` / `batched_chol_qr2` / `distributed_chol_qr2` provide two-pass
CholQR2 with Householder/TSQR fallback ($\lVert Q^\dagger Q - I\rVert \le 10^{-13}$).
For Hermitian $A$ near $I$ ($d = \lVert I - A\rVert_\infty < 1$),
`_metric_inverse_root` computes $Z = A^{-1/2}$ on face `panel_matmul` via
coupled Newton–Schulz:
$$T = \tfrac12(3I - ZY), \qquad Y \leftarrow YT, \qquad Z \leftarrow TZ, \qquad Y_0 = A,\ Z_0 = I, \tag{D 5}$$
with static trip count $\lceil\log_2(\ln\varepsilon_t/\ln d)\rceil$ (zero device sync).

## 5 Determinism, portability & per-stage plans {#portability}

Routing reads only shapes, deck keys, and min-agreed $\mathcal B$, so all ranks
follow identical collectives; switching local vs distributed routes agrees to
round-off ($\kappa\varepsilon$). Platform legs come from `lxkit.device_vendor`
(`cuda`, `rocm`, `cpu`; never raw `device.platform`), gated against XLA
([decisions § XLA reference](decisions.md#xla-reference)):

| operation | CUDA | ROCm (MI250X) | CPU |
|---|---|---|---|
| `eigh`, local / route (c) | `jnp.linalg.eigh` (cuSOLVERDn) | `eigh_local`: Householder + `lorrax_rocsolver_batched_eigh`, else `jnp.linalg.eigh` (+ Jacobi retry & finite/rank-0 guards) | `jnp.linalg.eigh` (LAPACK) |
| `eigh`, capacity route | cuSOLVERMp batched `syevd` (async `infos`, donated `4M`) | ELPA 1-stage batched (`lorrax_elpa_batched_eigh`) | ScaLAPACK batched `p{z,d}heevd` |
| `solve_lu`, distributed | cuSOLVERMp batched `getrf`/`getrs` (`mb <= 1020`, donated `3M+lu_ws`) | `one_device` within room, else `native2d` partial-pivot LU | ScaLAPACK batched `pXgetrf`/`pXgetrs` |
| `solve_lu`, local | `jnp.linalg.solve` | `solve_local` (`lorrax_rocsolver_lu_solve` > $2^{31}$ B span, checked `info`) | `jnp.linalg.solve` |
| distributed GEMM & active-range | `panel_matmul` (+ CUDA LHS) + NVRTC DMMA `lorrax_active_gemm_device` | `panel_matmul` (LHS off) + hipRTC MFMA `lorrax_active_gemm_device` | `panel_matmul` + JAX interval panels |
| active subspace | `active_devsize` (NVRTC, 0 sync) | `active_devsize` (hipRTC, 0 sync) | `CpuSubspacePlan` |
| k-convolution (`ffi.fft`) | nvidia-mathdx, XLA fallback | hipRTC `kdft` ($O(N\log N)$), XLA fallback | FFTW3-ABI host plans |

### Which stage takes which plan {#stage-plans}

`gw.gw_config.resolve_linalg` interprets `linalg = local | distributed | auto`:

| stage | `linalg = local` | `linalg = auto` | `linalg = distributed` |
|---|---|---|---|
| ζ `C_q` build & charge `eigh` | `P(None,'x','y')` 4D `panel_matmul` + checked face/1-$q$ donated `eigh` | same | same |
| ζ back-solve (per $G$ tile) | charge: face GEMMs $B(B^\dagger Z)$ or 2-GEMM `V_q`; currents: whole-tile LU on $q$-owner | same | same |
| W Dyson (`gw.w_isdf.solve_w`) | per-$q$ local LU (promotes to distributed when over budget) | `decide_route` | `plan('solve_lu', backend='distributed')` (1-$q$ donated `mb=988` when staged) |
| W ladder (`bse.w_ladder`) | face-sharded probe chunks (`1 GiB` policy) | same | same |
| `htransform`, `vq_interp`, QSGW $H_k$ | route (c) | `decide_route` | capacity whole-mesh |
| tangential constructor | $q$-local rounds, else face rounds with `decide_route` per eigh stack | same | same ([bispinor sectors §4](bispinor_tangential_w.md#sector-route)) |
| BSE matvec & W densify | face tiles via `SlabIO` & `shard_map`, $s n_k \mu^2 / P$ | same | same |

`LORRAX_COLLECTIVE_CHUNK_MB` (default `128`) bounds single emitted collective
payloads. For a complete worked CrI₃ 24×24 `P = 64` byte budget across CC/TT/CT
pencils, route-(c) eigh stacks, and `panel_matmul` stages, see
[bispinor tangential W §8](bispinor_tangential_w.md#sector-byte-budget).

## 6 Dense-LA Meta & Algorithmic Doctrine {#dense-la-meta}

Full $O(N^3)$ distributed eigensolves (`cuSOLVERMp`/`ELPA`/`ScaLAPACK`) and
general LU factorizations are **last resorts**, never defaults. Before adding or
modifying any dense linear algebra in GW, BSE, bandstructure, ISDF, or solvers,
apply these seven rules in order:

1. **Never use `eigh` purely for orthonormalization:** use 2-pass CholQR2 with
   Shifted-CholQR3 (`s = 11(n + \ell)\varepsilon\,\mathrm{tr}(G_1)`) for
   $\kappa \le 10^{11}$ (`distrib_la.batched_chol_qr2`, `distributed_chol_qr2`,
   `face_chol_qr2`), falling back to rank-revealing `eigh` or TSQR *only* when
   Cholesky fails on genuine rank deficiency.
2. **Never run full $O(N^3)$ `eigh` when only $k \ll N$ leading modes or a
   norm bound are needed:**
   - **Spectral norm / passivity bounds** ($\lVert A \rVert_2$, $\lambda_{\max}/\lambda_{\min}$):
     use matrix-free Lanczos ($O(20\,N^2)$, zero $N \times N$ materialization),
     never full `eigh` with discarded eigenvectors.
   - **Top-$k$ Hermitian / SVD directions** ($k \ll N$): use self-certified
     subspace iteration / rSVD (`batched_hermitian_subspace_eigh`,
     `_leading_subspace_face_kernel`, `_rsvd_face_*`) with **flop-breakeven**
     iteration caps, **per-row** exact fallback (never discard $B - 1$ converged
     rows when 1 row fails), and **orthogonal-complement zero-action
     certification** whenever rank-revealing fallback drops columns (prevents
     silent mode loss on multi-scale / $q = \Gamma$ head–body spectra).
3. **Never form dense $N \times N$ outer products $O O^\dagger$ or $R R^\dagger$
   from tall-skinny panels $O, R \in \mathbb{C}^{N \times r}$ ($r \ll N$):**
   work in the thin $r \times r$ basis ($O^\dagger O$ for scale; thin QR
   $R = Q_r R_r$ + $r \times r$ `eigh(R_r R_r^\dagger)` $\to U = Q_r W$ for
   exact $10^{-15}$-orthonormal left singular vectors without $1/\sqrt{\lambda}$
   division).
4. **Never factor the same operator twice across stages:** when a stage already
   diagonalizes $V_q$ or $C_q$, emit every needed power ($V_q^{1/2}$ **and**
   $V_q^{-1/2}$ via `cache_inv=True` in `_bank_coulomb.py`) or reuse cached
   factors before discarding `(vectors, lam)`, staying within the same peak HBM
   via host/disk `QStore` staging.
5. **Exploit structure — Cholesky & rational shifts over general `solve_lu` /
   full `eigh`:**
   - Strictly HPD/SPD systems (e.g. imaginary-axis Dyson $I - X \succeq I$,
     SPD active-set quadratic subproblems in `distrib_la.nonnegative`) prefer
     Cholesky (`potrf + potrs`, half the flops, zero pivoting comm) with
     automatic LU fallback on non-PD inputs.
   - Smooth rational spectral filters $C^2(C^2 + \alpha^2 I)^{-1}$ (e.g.
     `bse.vq_interp`) evaluate via one shifted linear solve
     $(C + i\alpha I)X = C \Rightarrow \tfrac12(X + X^\dagger)$ instead of full
     `eigh` + reconstruction GEMM.
   - Well-conditioned polar factors ($\sigma_{\min} \ge 10^{-2}\sigma_{\max}$,
     $\kappa \le 100$, e.g. Bloch overlaps in `distrib_la.polar`) use $n \times n$
     `eigh(A^\dagger A)` ($8\times$ fewer flops, $4\times$ less HBM, $< 10^{-13}$
     parity with Rayleigh refit + partial-isometry probe) and fall back to
     $2n \times 2n$ Hermitian dilation on ill-conditioned inputs.
6. **Default `chunk = 1`; batch ONLY for the two proven exemptions:**
   - At production $N_\mu$ ($m_{\text{loc}} \ge 512$, FP64 GEMM arithmetic intensity
     $\gg 15$ FLOP/byte), a single matrix (`b = 1`) already saturates GPU SMs/CUs.
     Never batch `b > 1` inside large-$N_\mu$ 2D-face GEMM/subspace kernels
     (`_leading_subspace_face_kernel` always walks 1 slab at a time — $1\times$ HBM,
     zero panel-split cliffs, no mixed-row fallback duplication).
   - **Exemption A (shared-work amortization):** keep all frequency samples in one
     `chi0(τ)` pass (`group_size = plan_cap` via `"device"` or `StreamedBank("host"|"file")`);
     never split into 2 passes ($2\times$ Green-pair FLOPs) to avoid `O_DIRECT` I/O.
   - **Exemption B (small/medium parallel local solves):** use the single canonical
     `common.stage_plan.choose_q_batch_width` (`ROUTE_BATCH_RESHARD`, $B_q = k \cdot P$,
     capped at $\le 25\%$ room) only so $P$ GPUs don't sit idle behind `one_device`
     or distributed latency on small-to-medium `eigh`/`solve_lu` stacks, collapsing
     smoothly back to `1` as $N_\mu$ grows.
7. **Zero pinned device constants & strict SPMD consensus inside dense-LA JITs:**
   construct `jnp.eye(ell)` and `jnp.arange(ell)` *inside* the traced function
   (never outside `@jit` / `@lru_cache`, which pins 70–268 MiB per cache entry
   and bloats StableHLO with hex constants); gather small replicated Grams via
   leading `axis=0` `all_gather` (Rule 5.2B); and broadcast rank-`(0,0)`
   local `cholesky`/`eigh` outputs and `pmin`-agree every loop/fallback predicate
   across `('x', 'y')` so ranks never diverge.

## 7. Shardy & Panel-Sharding Invariants {#shardy-invariants}

JAX's Shardy partitioner enforces strict batching and sharding contracts that can
pass single-`q` (`b == 1`) tests while crashing on multi-`q` (`b > 1`), magnetic,
or higher-memory runs. Every distributed panel/LA kernel must satisfy all five
invariants (mechanically enforced by `tools/lint/test_dense_la_and_shardy_lint.py`
and `tests/stress/test_stress_services_la.py::test_stress_shardy_batch_layout_and_dtype_matrix`):

1. **Explicit batch broadcasting before `lax.linalg` / `tri_solve_local`:**
   never pass a size-1 leading operand (e.g. `jnp.eye(ell)[None]`) against a
   `(b, ell, ell)` operand into `triangular_solve` / `tri_solve_local` — always
   `jnp.broadcast_to(eye_ell, g.shape)` (Rule LA-1B).
2. **All left-side lower triangular solves route through `distrib_la.tri_solve_local`:**
   never invoke raw `jax.lax.linalg.triangular_solve(..., left_side=True, lower=True)`
   outside `local_lu.py` (Rule LA-1A; guards ROCm's `> 2^31`-byte `trsm` bug).
3. **Explicit `out_shardings=` on `@distrib_la.cuda_lhs_jit` / `@jax.jit` wrappers:**
   never rely on XLA/Shardy to preserve `P(None, 'x', 'y')` across plain `@jit`
   wrappers without `out_shardings=` (Rule LA-2).
4. **Zero pinned `jnp.eye` / `jnp.arange` outside traced functions in `@lru_cache`:**
   build identity/index arrays inside the traced body so cache entries never pin
   HBM or emit hex constants into StableHLO (Rule LA-3).
5. **Mandatory `{b=1, b>1, ragged real_rows<b} × {3D, 4D} × {float64, complex128} × {face, batch}` testing:**
   every new or modified panel/sharded LA primitive must preserve exact output
   `NamedSharding` and pass Shardy lowering across all combinations in the
   stress matrix, with rank-`(0,0)` broadcast / `pmin` consensus on every host
   or control-flow branch.
