# Running on clusters

Device-count rules, per-GPU memory budgets, Green's-function sizing estimates, and reference Perlmutter runs.
{: .page-summary }

## Job rules {: #rules }

- **Square device count.** Launch one MPI rank per device with a perfect-square count: $P = 1, 4, 9, 16, 25, 36, \dots$. Non-square counts stop at startup with the two nearest valid squares (e.g. 32 GPUs / 8 Perlmutter nodes is invalid; 36 GPUs / 9 nodes is valid).
- **Homogeneous GPUs.** Mixing GPU models or memory capacities stops at startup. On Perlmutter multi-node jobs, request `-C 'gpu&hbm40g'` or `-C 'gpu&hbm80g'`.
- **Shared run directory.** Multi-node jobs must write to a filesystem mounted by every node (`$SCRATCH`, CFS for small files; keep `tmp/` on striped Lustre `$SCRATCH`). Node-local paths (`/tmp`, local NVMe) stop with an error on the first collective write.

Machine-specific launch commands are on [Installation](installation.md#routes).

## The memory budget {: #budget }

Stage planners share one per-device memory budget (decimal GB throughout this page). Leave `[expert]` [`memory_per_device_gb`](../drivers/gw/keywords.md#memory_per_device_gb) at `0` for the automatic budget; a positive value can only lower it.

| Device | Automatic budget (`linalg = "local"`) | Automatic budget (`linalg = "distributed"`) |
|---|---:|---:|
| A100-40GB | 31.6 GB | 28.7 GB |
| A100-80GB | 66.4 GB | 63.4 GB |
| MI250X GCD (Frontier) | 49.0 GB *(from 60.2 GB BFC arena)* | 49.0 GB |

These rounded examples use default outside-pool allowances; check the resolved budget in `gwjax.out` (`MEMORY PLAN`). On CPUs, the budget starts from node memory divided across ranks, noting that each added rank adds its own Python/JAX runtime, compiled programs, and host staging.

Check `MEMORY PLAN`, `TIMING`, pool/host peaks, `ISDF μ-batch plan`, and any `memory over budget` warnings in `gwjax.out` (`[system] verbose = true` prints full stage pricing receipts). Planners may fill available budget to widen batches, so an observed peak is not the minimum memory required. If no route fits, admission warns and chooses the lowest-memory route; a compiled executable larger than device memory stops before execution.

## How many processors? {: #how-many }

Use [`centroids`](../utilities/centroids.md) with its default `n_centroids = "auto"` and off-grid Coulomb refinement (`refine = "auto"`), which typically uses 32–56% fewer points than the unrefined conservative upper bound $N_\mu \approx 4S$, $S = (L^{1/3} + B^{1/3})^3$ ([ISDF §4](../theory/isdf.md#isdf-accuracy)). Storage may pad the physical count for the device mesh, so estimate memory from the **packed** centroid extent.

One full-zone complex128 Green's function takes

$$
G = 16\,n_s^2\,N_\mu^2\,N_k \quad\text{bytes},
$$

where $N_k$ is the **full** $\bk$-grid size and $n_s = 1$ (scalar), $2$ (spinor), or $4$ (bispinor). Face sharding `G_k(mu_X, nu_Y)` on an $X \times Y$ mesh divides leading storage by $P = XY$.

**Use $3G/P$ as a first planning estimate, not a hard guarantee.** For many-band runs, check the wavefunction carrier too: two-axis sharding `psi_k(n_X, s, mu_Y)` scales as $1/P$, while band-complete `psi_k(n, s, mu_Y)` scales as $1/\sqrt{P}$.

### Resident memory vs. measured peaks {: #resident-memory }

Leading resident-array tallies ($G$, $\psi$, $V$, $W$) do not equal total process memory:

- **Streamed tiles and workspaces:** $\zeta$-fit FFT buffers, Coulomb factors, compiled XLA temporaries, and vendor solver workspaces (cuSOLVERMp, ELPA, cuFFT/hipFFT) add on top of resident arrays and can dominate small-$\bk$-grid jobs.
- **Pool peak vs. physical NVML / host memory:** The reported device peak measures live usage inside the JAX device pool. Vendor tools (`nvidia-smi` / NVML) also include reserved pool slabs and outside-pool contexts (MPI/NCCL/RCCL communicators, cuFFT plans, HSA scratch). Always track both device peak and per-node host high-water (`VmHWM` / `ru_maxrss`), and never infer a smaller working $P$ simply by dividing a measured peak by card capacity.

## Local or distributed linear algebra {: #linalg }

Set `[expert]` [`linalg`](../drivers/gw/keywords.md#linalg) to `"local"` (default) or `"distributed"`. Local solves assign whole $N_\mu \times N_\mu$ matrices to individual devices; distributed solves shard matrices across the $P$-device mesh via cuSOLVERMp (CUDA), ELPA (ROCm), or ScaLAPACK (CPU).

`"local"` is a preference, not a hard override. For a $W$ Dyson batch of $Q$ stored $\bq$-rows, local routing stages in rounds of at most $P$ parents and prices the face-tiled $V, \chi^0, W$ stacks plus one whole parent ($V, \chi^0, W$) and one LU pair per rank:

$$
\frac{48\,Q N_\mu^2}{P} + 80\,N_\mu^2\ \text{bytes per GPU},
$$

plus provider workspace and live arrays. If local solves fit, they run (often faster when matrices are small); otherwise the planner switches to distributed solves automatically. Eigensolves follow the same fit-and-speed selection. Check the selected route in `gwjax.out`.

*(Platform note: on AMD ROCm, startup disables XLA communicator splitting automatically to keep independently cached RCCL groups safe across ELPA/XLA calls; no extra Frontier flag is needed.)*

## Reference runs on Perlmutter {: #examples }

These $G_0W_0$ benchmarks come from an **immutable historical snapshot from 23 October 2026**, pinned to commit [`2d2ca2f104`](https://github.com/jackmcarthur/lorrax/commit/2d2ca2f104a085876a573e8b1278a7874c479b98), using native full head corrections, default accuracy, and A100-80GB GPUs (automatic `local` budget 66.35 GB). Wall time is GW `total run` (including compilation, excluding preprocessing and queue wait). They document completed workloads rather than converged physical parameters or minimum GPU counts.

The downloadable archive uses legacy `[cohsex]` INI decks from that snapshot. LORRAX 1.0 still reads them (on current `main`, remove the retired `fermi_reference = mp1_fixed_n` line from the Fe deck) or converts them via `python -m common.deck_toml gw.in -o lorrax.toml`.

| System | Full $\bk$-grid / parents | Occ. bands | Sum bands | Physical $N_\mu$ | $n_s$ | Method | Resources | GW wall | Pool peak/rank |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| Si SOC, 2 atoms | 4×4×4 / 8 | 8 | 52 | 528 | 2 | GN-PPM | 4 GPUs, 1 node | 59.52 s | 9.71 GB |
| Al₂O₃, 10 atoms | 4×4×4 / 13 | 24 | 154 | 1584 | 1 | GN-PPM | 4 GPUs, 1 node | 39.23 s | 19.03 GB |
| Ferromagnetic bcc Fe | 8×8×8 / 59 | 18 (frac.) | 110 | 1099 | 2 | Tangential | 4 GPUs, 1 node | 353.07 s | 33.43 GB |
| Cr:Al₂O₃, 80 atoms | 2×2×2 / 4 | 395 | 2370 | 23700 | 2 | GN-PPM | 16 GPUs, 4 nodes | 915.12 s | 52.89 GB |

| Run | Setup | ISDF / Coulomb | Screening | Self-energy | QP update | Compiles / cache hits | Compile time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Si SOC | 13.27 s | 25.96 s | 9.21 s | 10.41 s | 0.58 s | 134 / 126 | 29.7 s |
| Al₂O₃ | 14.31 s | 13.88 s | 4.48 s | 5.96 s | 0.57 s | 10 / 271 | 2.4 s |
| Fe | 18.59 s | 63.29 s | 176.44 s | 87.07 s | 5.94 s | 497 / 29 | 139.73 s |
| Cr:Al₂O₃ | 16.04 s | 326.67 s | 139.50 s | 426.11 s | 6.49 s | 310 / 11 | 59.7 s |

- **Si SOC & Al₂O₃:** Band sums were widened to complete multiplets (48→52 and 144→154); Al₂O₃ uses a −24 eV $\Sigma$ grid covering deep valence states. Both pool peaks occurred in $\zeta$ fitting (host `ru_maxrss` 2.43 and 4.46 GB/rank).
- **Ferromagnetic bcc Fe:** 110 sum bands (112 padded), 1099 physical / 1100 packed centroids, tangential $W$ with 1099 poles per $\bq$ from 35 samples, bands 1–22 in $\Sigma$/QP. Pool-used peak was 33.43 GB/rank (within a 77.90 GB pool reservation; does not prove a 40 GB fit; host `VmHWM` 5.53 GB/rank) and retained the default `sigma_reads_past_w_support` warning.
- **Cr:Al₂O₃ (Al₃₁CrO₄₈, SOC):** 395 occupied spinor bands, 2370 sum bands, 23,700 physical / 23,712 packed centroids, explicit −75…2.75 eV $\Sigma$ range (831 quadrature nodes, 388.23 s; 3.02% GN invalid modes via `static_limit`). Pool peak was 52.89 GB/rank in $\zeta$ fitting = **2.94 $G/P$** (at $G/P = 17.99$ GB/rank; screening 41.39 GB, $\Sigma$ 44.85 GB; host `VmHWM` 15.97 GB/rank). See [case notes](../assets/cluster-references/2026-10-23/cr_al2o3_80/case_notes.txt).
- **Cache caveat:** Persistent compile caches had different warm/cold histories across rows, so wall times are not controlled cross-system speed comparisons.

Download the historical [input bundle (ZIP)](../assets/cluster-references/Lorrax_GPU_reference_inputs_2026-10-23.zip) and [reproduction notes](../assets/cluster-references/2026-10-23/README.txt), or inspect individual inputs and manifests: [Si](../assets/cluster-references/2026-10-23/si_soc/gw.in) ([record](../assets/cluster-references/2026-10-23/si_soc/manifest.json)), [Al₂O₃](../assets/cluster-references/2026-10-23/al2o3_10/gw.in) ([record](../assets/cluster-references/2026-10-23/al2o3_10/manifest.json)), [Fe](../assets/cluster-references/2026-10-23/fe_8x8x8/gw.in) ([record](../assets/cluster-references/2026-10-23/fe_8x8x8/manifest.json)), [Cr:Al₂O₃](../assets/cluster-references/2026-10-23/cr_al2o3_80/gw.in) ([record](../assets/cluster-references/2026-10-23/cr_al2o3_80/manifest.json)). Large wavefunction files remain in the NERSC archive listed in each manifest.
