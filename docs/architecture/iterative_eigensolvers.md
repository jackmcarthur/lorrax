# Iterative eigensolvers

LORRAX computes extremal eigenpairs of matrix-free operators via `src/solvers/`:
planned block Davidson for the NSCF Kohn–Sham Hamiltonian and Tamm–Dancoff BSE,
and structure-preserving block Davidson for the full (non-TDA) BSE at $Q = 0$
and finite $Q$. All dense basis algebra runs through
[`distrib_la`'s active subspace](../services/distrib_la/subspace.md) on
fixed-capacity buffers.

## What lives here & when to reuse it

| Task | Entry point | Source module | Vector sharding contract | Complexity / caveats |
|---|---|---|---|---|
| Matrix-free Hermitian lowest eigenpairs (composable, 1 `while_loop`) | `plan_davidson`, `plan_local_davidson`, `DavidsonPlan`, `DavidsonInfo` | `solvers.davidson_fixed` | `NamedSharding` with axis 0 unsharded, vector axes over all nontrivial mesh axes (or single device) | `complex128`; fixed capacity $M$; 2-tier block dispatch ($\le 2$ traced widths of `apply_h`); supports soft locking (`lock_converged`) & margin roots (`n_converge`, `margin_lock`) |
| Host convenience wrapper for planned Davidson | `davidson`, `LAST_RUN` | `solvers.davidson` | Same as `plan_davidson` (pass distributed arrays in `data=`) | Caches up to 8 plans by `plan_key`; default capacity `min(prod(vs), max(10*n_eig, 2*n_eig))`; returns host eigenvalues + distributed vectors |
| Full (non-TDA) BSE lowest roots (paired $Q=0$ or unpaired finite-$Q$) | `sp_davidson`, `sp_diagonal_precond`, `basis_capacity`, `STATUS_NAMES` | `solvers.bse_sp_davidson` | Same as `plan_davidson` (unpaired inserts unsharded pair axis of size 2 after row axis) | Host loop over fixed-shape `plan_subspace` kernels; single-pass power-of-2 bucketed applier; handles indefinite $\mathcal K$ (`on_indefinite='refuse'\|'continue'`) and Olsen preconditioning |
| Lightweight spectral-bounds Lanczos | `simple_lanczos_eig` | `solvers.lanczos` | Single-vector matvec | Python loop with full reorthogonalization + free $\alpha$-Hermiticity gate (`ALPHA_HERM_RTOL = 1e-9`); used by `solvers.dos` (jitted block Lanczos retired 2026-11-27) |
| Galerkin-Ritz pseudobands (v2) | `ritz_pseudobands_v2`, `PseudobandsResult` | `solvers.pseudobands_v2` | Local k-point wavefunctions | Uses `distrib_la.chol_qr2`; `solvers.pseudobands` v1 is retired (`GATE pseudobands_v1_retired`) |
| Gram rank whitening | `_rank_whitener` | `solvers.subspace_numerics` | Small replicated `(b, b)` Gram | Shared relative-cutoff whitener for both Davidson solvers |

## Why fixed capacity

Under `jax.jit`, array shapes are compile-time constants while a Davidson basis
grows every iteration. Both solvers allocate basis $V$ and images $HV$ once at
capacity $M$ and carry the active row count as a traced scalar. Every dense
subspace call (`store`, `project`, `gram`, `eigh`, `reconstruct`,
`orthogonalize`) touches only the active rows—with zero per-call host sync on
both CUDA and ROCm (`active_devsize`)—so arithmetic tracks the active basis
while executables reuse across k-points and Hamiltonians of the same shape.

## Planned Davidson {#planned-davidson}

```python
from solvers import plan_davidson, plan_local_davidson
from solvers.davidson_fixed import CONVERGED

# apply_h(data, vectors) -> vectors
# precondition(data, residuals, eigenvalues, vectors) -> corrections
plan = plan_local_davidson(apply_h, precondition, n_eig=128, capacity=1280,
                           vector_shape=(n_spinor, n_G))
exe = plan.solve.lower(data, initial, 1e-8, 100).compile()   # once
values, vectors, info = exe(data, initial, 1e-8, 100)        # per Hamiltonian
assert int(info.status) == CONVERGED
```

**Signature:**
`plan_davidson(apply_h, precondition, *, n_eig, capacity, vector_shape, vector_sharding=None, lock_converged=False, n_converge=None, margin_lock=1.0) -> DavidsonPlan`
(`plan_local_davidson` is the one-device specialization with the same algorithm).

- **Capacity and validation:** requires `1 <= n_eig <= prod(vector_shape)` and
  `capacity >= min(2 * n_eig, prod(vector_shape))`. `capacity` is capped at
  `prod(vector_shape)` (preventing unreachable oversizing on near-full-spectrum
  solves). Corrections are clipped to remaining basis slots; an exhausted space
  failing its residual check returns `NO_DIRECTIONS`.
- **Operator data as argument:** pass Hamiltonian arrays in `data` (never
  capture distributed arrays in closures), so one executable serves every
  k-point and `solve.lower(...)` works on `ShapeDtypeStruct`s.
- **Solve signature:** `plan.solve(data, initial, tolerance=1e-8, max_iterations=100, stall_patience=0)`
  with `initial (n_eig, *vector_shape)` `complex128`. `tolerance`,
  `max_iterations`, and `stall_patience` are traced scalars (not compile keys).
- **Soft locking and margin roots:**
  - `lock_converged=True` stops generating corrections for passing roots while
    keeping them in the basis and re-checking their true residuals every step.
  - `n_converge` (`<= n_eig`) restricts the convergence and stall checks to the
    lowest `n_converge` roots; the remaining `n_eig - n_converge` are margin
    roots guarding boundary multiplets.
  - `margin_lock >= 1.0` (with `lock_converged=True` and `n_converge < n_eig`)
    locks margin roots once their residual drops below `margin_lock * tolerance`.
- **2-tier active block dispatch (`_active_blocks`):** instead of tracing an
  $O(\log_2 n_{\mathrm{eig}})$ binary-tail ladder, `apply_h` is traced at **at
  most two widths**: full `n_eig` and one power-of-two small tier
  `_tail_block_width(n_eig)` ($\le \lfloor n_{\mathrm{eig}}/4\rfloor$, min 1).
  For `rank > n_eig // 2`, it promotes to one full-width call (zero-padded tail
  masked out by the solver); for `1 <= rank <= n_eig // 2`, it issues
  `ceil(rank / small)` calls at width `small`. `apply_h` must accept both
  widths and contain no cross-rank collectives for independent per-k solves.
- **One iteration:** projected `subspace.eigh` → `reconstruct` Ritz vectors $x$
  and $Hx$ → true residuals $r = Hx - \lambda x$ → `precondition` → CGS2
  `orthogonalize` against basis (or Ritz block on restart) → `_whiten` via
  `_rank_whitener` + `normalizer.normalize` → 2-tier `apply_h` → `store` and
  incremental `project`. Restarts from current Ritz vectors when
  `active + n_eig > capacity`.
- **Host API (`solvers.davidson.davidson`):** delegates to `plan_davidson` with
  `plan_key` caching (up to 8 plans), `data=` passthrough, optional 2- or 3-arg
  preconditioner, and `LAST_RUN` final snapshot. Raises on `BAD_INITIAL`,
  `BAD_TOLERANCE`, and `NONFINITE`.

**Status contract (`DavidsonInfo`):** holds `status`, `iterations`, `matvecs`
(initial block included), `restarts`, `active_size`, and `residuals`. Status
codes: `CONVERGED` (all tested residuals `< tolerance * max(1, |λ|)`),
`ITERATION_LIMIT`, `NO_DIRECTIONS`, `BAD_INITIAL`, `NONFINITE`, `BAD_TOLERANCE`,
`STALLED` (`stall_patience > 0` steps without a 1% worst-residual drop). Always
inspect `info.status`.

**Memory:** `2 * capacity * prod(vector_shape)` `complex128` for `basis` and
`images`, `capacity²` for `projected`, `capacity * n_eig` for `coefficients`,
plus `subspace.workspace_specs` and `normalizer.workspace_specs` (exposed via
`plan.workspace_specs`). Capacity buffers update in place and never cross
`lax.cond` outputs.

## Structure-preserving Davidson {#structure-preserving-davidson}

`solvers.bse_sp_davidson.sp_davidson(apply_pair, X0, *, precondition=None, data=(), n_converge=None, capacity=None, max_iter=100, tol=1e-8, stall_patience=20, lock_converged=True, margin_lock=1.0, on_indefinite='refuse', metric_tol=1e-8, refusal_notes=None, plan_key=None, verbose=True, paired=True, precondition_vectors=False)`
solves the lowest roots of the full (non-TDA) BSE problem (`full_bse_solver = davidson`;
[BSE](bse.md#solvers)):

$$H\begin{pmatrix}X\\Y\end{pmatrix}=\omega\begin{pmatrix}X\\Y\end{pmatrix},\qquad
H=\begin{pmatrix}A&B\\-\bar B&-\bar A\end{pmatrix},\qquad A=A^\dagger,\quad B=B^{\mathsf T},\qquad X^\dagger X - Y^\dagger Y = 1.$$

**Paired form (`paired=True`, default at $Q = 0$).** Accesses the operator only
through the real-linear pair applier (`bse_stack_matvec.build_bse_stack_pair_matvec`)
at sign $s = +1$:

$$M(x) = Ax + B\bar x = \mathrm{pair}(x, +1), \qquad \mathrm{pair}(x, -1) = -\mathrm i\,M(\mathrm i x). \tag{1}$$

With real-orthonormal basis $\mathrm{Re}(W^\dagger W) = I$ and trial space
$\mathrm{span}_{\mathbb C}\{[w_j;\bar w_j]\}$ ($Z = [W; \bar W]$),
$\mathcal K = \begin{pmatrix}A&B\\\bar B&\bar A\end{pmatrix}$, and
$\Sigma = \mathrm{diag}(I, -I)$:

$$Z^\dagger Z = 2I,\qquad Z^\dagger\mathcal K Z = 2M_r,\qquad Z^\dagger\Sigma Z = 2\mathrm i S,\qquad
M_r = \mathrm{Re}(W^\dagger M W),\quad S = \mathrm{Im}(W^\dagger W). \tag{2}$$

The Galerkin pencil

$$M_r\,c = \omega\,(\mathrm i S)\,c \tag{3}$$

is solved on host via Shao et al. (LAA 488, 2016, Alg. 1): $M_r = L L^{\mathsf T}$,
Hermitian $\mathrm i L^{-1} S L^{-\mathsf T}$ has eigenvalues $\pm 1/\omega$,
and $c = L^{-\mathsf T} y / \sqrt{2/\omega}$. Ritz pairs, residuals, and
corrections (no extra pair call for residuals) are:

$$X = \sum_j c_j w_j,\qquad Y = \overline{\sum_j \bar c_j w_j},\qquad
X_i^\dagger X_j - Y_i^\dagger Y_j = c_i^\dagger (2\mathrm i S) c_j = \delta_{ij}, \tag{4}$$

$$R_X = \sum_j c_j M w_j - \omega X,\qquad R_Y = -\overline{\sum_j \bar c_j M w_j} - \omega Y,\qquad
\rho = \frac{(\lVert R_X\rVert^2 + \lVert R_Y\rVert^2)^{1/2}}{(\lVert X\rVert^2 + \lVert Y\rVert^2)^{1/2}}, \tag{5}$$

$$t_X = \frac{R_X}{D - \omega + \epsilon},\qquad t_Y = -\frac{R_Y}{D + \omega + \epsilon},\qquad
a = t_X + \bar t_Y,\qquad b = -\mathrm i\,(t_X - \bar t_Y). \tag{6}$$

Restart rotates onto the real span of the Ritz block with zero pair calls:

$$Q = \mathrm{orth}_{\mathbb R}[\mathrm{Re}\,C,\ \mathrm{Im}\,C],\qquad
W \leftarrow Q^{\mathsf T} W,\quad MW \leftarrow Q^{\mathsf T} MW,\quad
M_r \leftarrow Q^{\mathsf T} M_r Q,\quad S \leftarrow Q^{\mathsf T} S Q. \tag{7}$$

Because $M$ is real-linear, Gram–Schmidt (`_real_cgs2` built from `gram` +
`reconstruct`), whitening (`_rank_whitener`), and restarts use real
coefficients only.

**Guarantees & indefinite $\mathcal K$.** When $\mathcal K \succ 0$, Ritz values
are real, come in exact $\pm$ pairs, bound exact roots from above, and
$\lambda_{\min}(M_r) \ge \lambda_{\min}(\mathcal K)$ gives a free stability
margin. Relative asymmetry of $\mathrm{Re}(P^\dagger M P)$ above `metric_tol`
refuses (`GATE sp_davidson_operator`). When
$\lambda_{\min}(M_r) \le 10^{-13}\max_i |(M_r)_{ii}|$:
- `on_indefinite='refuse'` (default) raises `GATE sp_davidson_definite`.
- `on_indefinite='continue'` separates unstable (complex) and non-positive
  positive-type roots via a host QZ solve (using `ROOT_NOISE = 100.0` near zero)
  and solves the remaining stable roots via Cholesky on the better-conditioned
  $S$- or $M_r$-orthogonal complement. Returned order: unstable roots (scaled
  to $X^\dagger X + Y^\dagger Y = 1$), non-positive real roots, positive roots.

<a id="the-unpaired-form"></a>**The unpaired form (`paired=False`).** At finite
pair momentum $Q \ne 0$, conjugation symmetry generally fails, leaving the
Hermitian pencil

$$\mathcal K z = \Omega\,\Sigma z,\qquad
\mathcal K = \begin{pmatrix}A&B\\B^\dagger&A'\end{pmatrix} = \mathcal K^\dagger,\qquad
\Sigma = \mathrm{diag}(I, -I). \tag{8}$$

`apply_pair(data, Z)` applies complex-linear $\mathcal K$ to pair rows
`Z = [X; Y]` of shape `(b, 2, *vs)` (1 row = 2 pair calls). Basis vectors
$v_j = [x_j; y_j]$ are complex-orthonormal; projected Hermitian $G = V^\dagger \mathcal K V$
and $\tilde S = V^\dagger \Sigma V$ solve $G c = \Omega \tilde S c$ via complex
Cholesky ($G = L L^\dagger$, $L^{-1}\tilde S L^{-\dagger}$ eigenvalues
$1/\Omega$). Start block is `[X0; 0]`; capacity counts pair vectors (half the
real-form count, same storage). Under `on_indefinite='continue'`, negative-type
roots at $\Omega \ge 0$ (from $-Q$) are kept in the basis for $G$-definiteness
without being returned. Known unpaired limits (stress run 2026-11-27): exact
diagonal operators with small margin can stop on an invariant subspace;
$\lambda_{\min}$ bounds $\mathcal K$ only over the explored positive-type
space; positive-definite $\mathcal K$ with $0 < \lambda_{\min} < 10^{-13}\max|G_{ii}|$
is classified indefinite.

<a id="olsen-correction"></a>**The Olsen correction**
(`sp_diagonal_precond(olsen=True)` with `sp_davidson(precondition_vectors=True)`):
given $t = (H_D - \Omega)^{-1} r$ and $u = (H_D - \Omega)^{-1} z$, subtracts the
$\Sigma$-component along the Ritz pair:

$$\epsilon = \frac{z^\dagger \Sigma t}{z^\dagger \Sigma u},\qquad t_{\mathrm{Olsen}} = t - \epsilon u,\qquad z^\dagger \Sigma\, t_{\mathrm{Olsen}} = 0.$$

Applies to both paired and unpaired forms (and reduces to TDA Olsen at $Y=0$),
making small `epsilon_shift` safe.

**Host loop on fixed-capacity buffers.** Because the small projected solve
needs real/complex Cholesky, triangular solves, and (for indefinite $\mathcal K$)
QZ on host, the outer iteration runs on host while all vector storage remains
fixed-shape on device via `plan_subspace` (`store`, `gram`, `reconstruct`),
reused across solves via `plan_key`. Rank 0's host projected solve is broadcast
to every rank (`_from_rank0`) so host LAPACK rounding cannot diverge control
flow.

**Single-pass power-of-two bucketed applier (`apply_rows`).** To apply $M$ (or
$\mathcal K$) to `rank` new rows without recompiling for every integer `rank`
or running multiple operator passes per iteration, `apply_rows` rounds `rank`
up to a single bucket width $\min(2 n_b, 2^{\lceil\log_2(\mathrm{rank})\rceil})$
(zero-padded rows `[rank, bucket)` are ignored by `extend` and `add_panels`),
keeping one full-operator pass per iteration and $O(\log_2(2 n_b))$ compiled
applier shapes.

| step (paired form) | `plan_subspace` op | collectives (2×2 mesh) |
|---|---|---|
| Ritz vectors, residuals, corrections (4)–(6) | `reconstruct`, row norms | two all-reduces of $(n_b,)$ norms |
| real CGS2 on $2 n_b$ corrections | `gram`, `reconstruct` (2×2); block `gram` (2×) | six `ordered_psum`s: four $(M, 2n_b)$ + two $(2n_b, 2n_b)$ |
| apply $M$ to kept rows | single bucketed applier call | applier's own |
| store & extend $M_r, S$ | `store`, `gram` (2×; 3× unpaired) | two `ordered_psum`s of $(M, 2n_b)$ (three unpaired) |
| restart (7) | `reconstruct`, `store` | none |

**Return & verification.** Returns `(omega, X, Y, info)`. `info['status']`
uses `STATUS_NAMES` (`CONVERGED`, `ITERATION_LIMIT`, `STALLED`,
`NO_DIRECTIONS`, `INDEFINITE`, `NOT_SYMMETRIC`, etc.); callers gate on
`CONVERGED` (`bse_nontda`: `GATE nontda_davidson_converged`). `info` reports
`pair_calls`, `pair_calls_per_root`, `root_corrections`, `restarts`, `lam_min`,
`indefinite_at`, `n_unstable`, `n_negative`, `n_stable_tested`, `metric_asym`,
`orth_err`, `sigma_err`, `paired`, and `seconds`. Verified against dense
oracles to $\le 4\times 10^{-14}$ eV (definite, 240 transitions, 1 and 4
devices) and $\le 5\times 10^{-12}$ eV (unstable roots) in
`tests/unit/test_unit_bse_sp_davidson.py`, `tests/unit/test_unit_bse_sp_davidson.py`,
`tests/unit/test_unit_bse_full_davidson.py`, and `tests/unit/test_unit_bse_finite_q.py`.

## Consumers

| solver | caller | operator |
|---|---|---|
| planned Davidson (`plan_davidson` / `davidson`) | `psp.run_nscf` ([NSCF Hamiltonian](nscf_hamiltonian.md)); `bse.bse_solve` (`solver = davidson`, default); `bse.exciton_bands` per $Q$ | $H_k$ on the $G$ sphere; TDA BSE Hamiltonian |
| structure-preserving Davidson (`sp_davidson`) | `bse.bse_nontda` (`full_bse = true`, `full_bse_solver = davidson`); `bse.exciton_bands` per $Q$ | full BSE pair applier $AX + B\bar X$ (`paired=True`) or Hermitian $\mathcal K$ on pair rows (`paired=False`) |
| `simple_lanczos_eig` | `solvers.dos.estimate_spectrum` | spectral bounds for DOS windowing |
