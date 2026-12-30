# Dense solves and GEMMs on P devices

Dense linear algebra on matrices of side $N_\mu$ or pencil width runs across a
square $P = p \times p$ mesh (`('x', 'y')`, $s = 16$ B `complex128`, budget
$\mathcal B$ in [memory model](memory-model.md#budget); API and `eta_mp` in
[`distrib_la`](../services/distrib_la.md); mesh rationale in [decisions](decisions.md)).

## Layouts and the moves between them {#2-layouts-and-the-moves-between-them}

| Layout | `PartitionSpec` | Per-rank piece | Primary use |
|---|---|---|---|
| Face | `P(None,'x','y')` | $(B, n/p, n/p)$ | Large $O(N_\mu^2)$ objects at rest; SUMMA GEMM, distributed `eigh`/`LU`/`potrf` |
| Slab | `P(None,('x','y'),None)` | $(B, n/P, n)$ | Column/row selections and joins between two `all_to_all`s |
| Batch | `P(('x','y'),None,None)` | $B_p/P$ whole matrices | Route-(c) rank-local solves; resident factors (`batch_layout`) |

- **Face ↔ batch (`distrib_la._batch_reshard`):** one `all_to_all` over
  `('x','y')` inside `shard_map` (`_face_to_batch_pair` packs `(A, B)` along
  axis 2 for `solve_lu`; `reshard_rounds_call` pipelines `rounds >= 2` via
  1-stage `lax.scan`). Movement-only face↔slab/axis reshards live in
  `common.staged_reshard` (`face_to_batch_reshard`, `batch_to_face_reshard`,
  `permute_sharded_axis`, `concatenate_sharded_axis`, `band_to_product_r_reshard`).
- **Why `ROUTE_BATCH_RESHARD` does not scale to large square meshes ($P = 64\text{–}576+$, $N_\mu = 60\text{–}200\text{k}$):**
  1. **$O(N_\mu^2) = O(P)$ HBM wall ($N_\mu \ge 15\text{–}30\text{k}$):** under
     weak scaling ($N_\mu^2/P = O(1)$), one whole matrix costs $16 N_\mu^2$/rank
     (local `eigh` $8 n^2 s$: 51.2 GB at 20k, 460.8 GB at 60k; `solve_lu`
     $5 n^2 s$: 288 GB at 60k). Production Class II solves run on the 2-D face.
  2. **$n_b < P$ GPU-idle wall:** $u_{\text{local}} = n_b / (\lceil n_b/P\rceil P)$
     idles 89%–99.8% of GPUs at $P = 576$, $Q_{\text{irr}} = 1\text{–}64$.
     `decide_route` switches once $u_{\text{local}} < \eta_{\text{mp}}$, and
     `common.stage_plan.choose_q_batch_width` gates batched local width against
     `n_q` and stage room (collapsing to `chunk = 1` as $N_\mu$ grows).

### What GSPMD / Shardy emits {#what-gspmd-emits}

In JAX 0.9+/0.12, GSPMD and Shardy **stopped printing** involuntary
rematerialization warnings while still emitting silent $P$-fold replication on
multi-step permutations (`P(None,'x','y') <-> P(('x','y'),None,None)`), bare
`a - a.conj().T` / `swapaxes` on `P(...,'x','y')`, or runtime-start
`dynamic_slice` on a sharded axis. Always use explicit 2-stage `all_to_all` and
`to_transpose_partner`/`transpose_xy` inside `shard_map(check_vma=False)`, keep
`with_layout_constraint` inside `shard_map` (bare `Layout` outside drops
sharding), and check HLO for `all-to-all-start`/`-done`.

## Distributed products: SUMMA, `batch_gram`, and `common.contract_bands`

### The panel loop {#the-panel-loop}

`distrib_la.panel_matmul` computes $C_q = A_q B_q$ on square `p × p` faces
`P(None,'x','y')` as batched 2-D SUMMA inside one `shard_map` ($8 B m n k / P$
FLOPs/rank; $O(s B (m+n) k / p)$ comms/rank):

- **Interleaved panels & `K_TARGET = 512`:** gathers `w` local cols/owner
  ($p w \le k_\ell$, two live panels within `panel_bytes`, floored by
  `K_TARGET = 512` and bucketed `lxkit.memory.room_cap_bytes`); the final panel
  clamps and zeros overlap columns in `A` (mesh-invariant `lax.scan` HLO for
  $n_p \ge 4$).
- **Kernels & overlap:** `bounds` dispatches zero-sync `lorrax_active_gemm_device`
  (CUDA DMMA / ROCm MFMA, fusing `weights`/`conj_b`) or CPU interval panels;
  unbounded GPU stacks ($n_p \ge 3$) accumulate in place (`beta=1`) via
  `lorrax_cublas_local_prepared_active_range_gemm`. Top-level multi-GPU CUDA
  enables `cuda_lhs_jit`; ROCm keeps LHS off. Both gathers of panel `j+1` run
  behind the GEMM of panel `j` only because two collectives may be in flight
  (`cuda_lhs_compiler_options`) and nothing consumes a gathered panel inside its
  own trip (both travel contraction-major and are turned in `product`, not on
  arrival). The option alone does not show this: `tests/stress` `test_gpu_2_*`
  reads the compiled schedule.
- **One real operand:** `distrib_la.matmul` multiplies a `float64` with a
  `complex128` stack in half the flops. Real and imaginary part of the complex
  tile lie side by side, as twice the columns (on the left: twice the rows) of
  one real product.
- **`batch_gram` & flat mesh:** `batch_gram` slices optional `(row_slice,
  col_slice)` on resident batch factors, runs local active-range GEMM, and sends
  only the output slab to `P(None,'x','y')` via one `all_to_all` (zero SUMMA;
  `partner=True` avoids copying $b_I$). Flat-mesh `project_out`/`column_norms`/
  `replicated_gram` live in [`distrib_la`](../services/distrib_la.md#flat-mesh).

### Band projection (`common.contract_bands`)

`contract_bands_block_reshard(mesh_xy, channels="none"|"split_reim", extra="none"|"leading"|"minor", axes=("x","y"), layout="legacy"|"face"|"axis", face_shape=...)`
owns $\mathrm{out}[e?,k,m,n] = \sum_{s,\mu,s',\nu} \overline{\psi_L}[k,m,s,\mu]\,O[e?,k,s,\mu,s',\nu]\,\psi_R[k,s',\nu,n]$,
returning `(nk, m, n)` at `P(None, ax_x, ax_y)` without materializing `(m, n, k)` or `(μ, μ)` on one rank. Factories are collective (`warm_mesh_cliques`, [transports](../environment/transports.md)); `axes[1]` must be the mesh's minor node-local axis so the larger $\nu$-side `ordered_psum_scatter` stays intra-node.

| `layout` | Operands & mechanism | Consumers |
|---|---|---|
| `legacy` | Band-replicated $\psi$: right GEMM → `ordered_psum_scatter('y')` → left GEMM → `ordered_psum_scatter('x')` | `bse_ring_comm`, `wavefunction_bundle` |
| `face` | Band-distributed $\psi$ (`1/P`): `prepare` (`ppermute` + `all_to_all('y')`) → chunked `accumulate` (`all_gather('x')`, `ordered_psum_scatter('y')`) → `finish` (`reduce_scatter_to_band_block`) | GW $\Sigma$ (`cohsex`, `photon`, `sector_sigma`) |
| `axis` | All bands local, $\mu$ on one axis: local slab contraction + single `reduce_scatter_to_band_block` | `ppm_tau_kernel` $\tau$ row-pass stream |

Mixed `f64 × c128` right GEMMs split complex operands into pure `f64` GEMMs;
CPU right GEMMs route through `lorrax_mklblas_gemm_batch` (`LORRAX_BANDS_GEMM_FFI`,
[FFI layout](ffi_layout.md#adding-a-dial)); padded band axes require
`authenticate_padded_axis` ([padding](padding.md)).

## Per-stage plans {#stage-plans}

The `linalg` deck dial is **retired** — routing is automatic via `distrib_la.decide_route` ([`distrib_la`](../services/distrib_la.md#eigh-stack); debug override `LORRAX_FORCE_DISTRIBUTED_LA=1`). Dense `eigh` deflates zero rows, runs the 8-probe $64 n\varepsilon$ check ([`distrib_la`](../services/distrib_la.md#dense-factorizations)), and restricts `real_rows` to batch layout (pass `None` on 2-D face stacks). Legs come from `lxkit.device_vendor` and gate against XLA ([decisions](decisions.md#xla-reference)).

> **Orbit-packed centroid interior zero pads:** GW runtime operators in `PackedCentroidBasis` carry **per-shard interior zero pads** rather than a global suffix ([padding §2](padding.md#orbit-packed-runtime-centroids)); mask inactive slots via `basis.packed_roundtrip_keep_mask` before dense linear algebra.

| Stage | Automatic dense-LA route (`decide_route` / stage planner) |
|---|---|
| $\zeta$ `C_q` build & charge `eigh` | `P(None,'x','y')` 4-D `panel_matmul` + checked face/1-$q$ donated `eigh` |
| $\zeta$ back-solve & `V_q` | Charge: face GEMMs or 2-GEMM `V_q`; currents: whole-tile LU on $q$-owner |
| W Dyson (`gw.w_isdf.solve_w`) | `decide_route` → local-batch or 1-$q$ donated cuSOLVERMp `mb <= 1020` (`3M + lu_ws`) / `native2d` |
| `htransform`, `vq_interp`, QSGW $H_k$ | `decide_route` → route-(c) local-batch or whole-mesh capacity solver (`eigh` / shifted LU) |
| Tangential constructor | $q$-local rounds when fitting, else face rounds + `decide_route` ([sectors](bispinor_tangential_w.md#sector-route), [bytes](bispinor_tangential_w.md#sector-byte-budget)) |
| BSE matvec & W densify | Resident face tiles via `SlabIO` & `shard_map`, $s N_k N_\mu^2 / P$ |

## Dense-LA Meta & Algorithmic Doctrine {#dense-la-meta}

Full $O(N^3)$ distributed `eigh` and general `solve_lu` are **last resorts**.
Apply LORRAX's primitives in order (details in [`distrib_la`](../services/distrib_la.md) and [tangential model](tangential_model.md)):

1. **Matrix-free / low-rank first:**
   - Adaptive 4× rSVD (`tangential_directions._rsvd_adaptive_ladder`, lazy fallback outside main Krylov HLO).
   - `b = 1` face subspace iteration + regenerated zero-action complement certification (`_leading_subspace_face_kernel`, `_SUBSPACE_FACE_SEED`).
   - Matrix-free 24-step DGKS Lanczos passivity (`tangential_gates._face_lanczos_passivity_kernel`).
2. **Tall-skinny QR & compact carriers:**
   - $O(1)$-HBM row-panel CholQR2 / sCholQR3 (`distrib_la.face_chol_qr2`, panel cap owned by `face_chol_qr2`).
   - `_metric_inverse_root` (Taylor / coupled Newton–Schulz), `face_ritz_carrier` ladder snapping (avoiding prime-tile `mb = 1` cuSOLVERMp cliffs), `compact_ritz_carrier` (`_COMPACT_EVEN_MAX_RUNGS = 2` in `tangential_constructor._select_bounded_compact_width`), and distinct negative sentinels for inert pads (required by rocSOLVER `zheevd`).
3. **Reuse & structure before full solves:**
   - Single-pass $V^{\pm 1/2}$ + `k=8` Frobenius probe + off-GPU `gw.response_bank._DysonVPlusCache`.
   - `distrib_la.polar_factor` $A^\dagger A$ fast path before $2n$ dilation (`_shifted_normal` avoids cuSOLVERMp STEDC `info=4`); shifted LU for rational filters (`vq_interp`); Cholesky (`distrib_la.cholesky_factor`) on HPD/SPD systems.
   - Definite inverses across nodes: `distrib_la.block_inverse` / `block_cholesky` (products only, no panel latency; `gw.band_tail_algebra`).
4. **Distributed dense solves:**
   - `distrib_la.decide_route` (`chunk = 1` default; batching only via `common.stage_plan.choose_q_batch_width` or shared-work `StreamedBank`), donated cuSOLVERMp LU capped at `mb <= 1020` with analytic `lu_workspace_model` ([`distrib_la` § quirks](../services/distrib_la.md#size-route)).

## Shardy & Panel-Sharding Invariants {#shardy-invariants}

Gated by `tools/lint/test_dense_la_and_shardy_lint.py` and `tests/stress/test_stress_services_la.py`:

1. **Explicit batch broadcast before `lax.linalg` / `tri_solve_local`:** always `jnp.broadcast_to(eye_ell, g.shape)`, never size-1 leading arrays.
2. **Left-lower triangular solves route via `distrib_la.tri_solve_local`:** never call raw `lax.linalg.triangular_solve(..., left_side=True, lower=True)` outside `local_lu.py` (guards ROCm $>2^{31}$ B `trsm` bug).
3. **Explicit `out_shardings=` on `@cuda_lhs_jit`/`@jax.jit` & CUDA-only top-level `cuda_lhs_jit`:** never assume Shardy preserves `P(None,'x','y')`; never enable `cuda_lhs_jit` inside nested `jit` or on ROCm (RCCL deadlock).
4. **Zero pinned `jnp.eye`/`jnp.arange` outside `@jit` & layout guards:** construct inside traced bodies; gather replicated Grams along leading `axis=0` (avoiding Shardy non-leading gather replication); drop size-1 `q` axes + `optimization_barrier` before `with_sharding_constraint`; use bucketed/static room only (never raw `memory.room()`), with rank-`(0,0)` broadcast and `pmin` consensus on every branch.
