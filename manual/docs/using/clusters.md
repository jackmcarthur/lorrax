# Running on clusters

How many GPUs a calculation needs: the job rules, the per-GPU budget, a Green's-function size estimate, and real Perlmutter runs.
{: .page-summary }

## Job rules {: #rules }

LORRAX enforces three basic layout rules across all cluster jobs. First, launch one MPI rank per device with a perfect-square device count: $P = 1, 4, 9, 16, 25, 36, \dots$. Any other count stops at startup and reports the two nearest valid squares—for example, 32 GPUs on 8 Perlmutter nodes is invalid, whereas 36 GPUs on 9 nodes is valid.

Second, every rank in a job must use the same GPU model and memory capacity, or startup stops with an error. On Perlmutter multi-node jobs, request `-C 'gpu&hbm40g'` or `-C 'gpu&hbm80g'` explicitly so Slurm does not mix memory classes.

Third, multi-node jobs must write to a shared filesystem mounted on every node, such as `$SCRATCH` or CFS for small files, keeping `tmp/` on striped Lustre `$SCRATCH`. Pointing a multi-node job at node-local storage such as `/tmp` or local NVMe stops with an error on the first collective write. Machine-specific launch lines are collected on [Installation](installation.md#routes).

## The memory budget {: #budget }

Stage planners share a single per-device memory budget, reported in decimal GB throughout this page. Leave `[expert]` [`memory_per_device_gb`](../drivers/gw/keywords.md#memory_per_device_gb) at `0` for the automatic budget; setting a positive value can only lower it.

| Device | Automatic budget (`linalg = "local"`) | Automatic budget (`linalg = "distributed"`) |
|---|---:|---:|
| A100-40GB | 31.6 GB | 28.7 GB |
| A100-80GB | 66.4 GB | 63.4 GB |
| MI250X GCD (Frontier) | 49.0 GB | 49.0 GB |

These rounded planning figures assume default outside-pool allowances; always check the resolved budget printed under `MEMORY PLAN` in `gwjax.out`. On CPUs, the budget starts from node memory divided across the node's ranks. Adding ranks on a single CPU node divides distributed arrays, but each rank also adds its own Python and JAX runtime, compiled programs, and host staging buffers, so watch the combined node usage alongside the largest rank.

Inspect `MEMORY PLAN`, `TIMING`, pool and host peaks, the `ISDF μ-batch plan`, and any `memory over budget` warnings in `gwjax.out`; setting `[system] verbose = true` prints detailed per-stage memory breakdowns. Because a planner may fill the available budget to run wider batches, an observed peak is not the minimum memory required by that input. If no route fits inside the budget, the planner warns and selects the lowest-memory route available, whereas a compiled executable larger than device memory stops before execution.

## How many processors? {: #how-many }

Use [`centroids`](../utilities/centroids.md) with its defaults `n_centroids = "auto"` and `refine = "auto"`. Off-grid Coulomb refinement typically needs 32–56% fewer points than the conservative unrefined estimate $N_\mu \approx 4(L^{1/3} + B^{1/3})^3$ discussed in [ISDF accuracy](../theory/isdf.md#isdf-accuracy). Because storage may pad the physical point count to align with the device mesh, base memory estimates on the **packed** centroid extent rather than the physical point count.

One full-zone `complex128` Green's function requires

$$
G = 16\,n_s^2\,N_\mu^2\,N_k \quad\text{bytes},
$$

where $N_k$ is the **full** $\bk$-grid size and $n_s$ is $1$ for scalar, $2$ for spinor, or $4$ for bispinor wavefunctions. Two-dimensional face sharding across the $X \times Y$ device mesh divides this leading storage by $P = XY$.

Use **$3G/P$ as a first planning estimate, not a hard guarantee.** For runs with many bands, check the wavefunction storage as well: sharding both the band and centroid axes scales wavefunction memory as $1/P$, whereas holding complete bands on each rank while sharding only the centroid axis scales as $1/\sqrt{P}$.

### Resident memory vs. measured peaks {: #resident-memory }

Leading resident arrays ($G$, $\psi$, $V$, and $W$) do not equal total process memory. Streamed tiles and workspaces—including $\zeta$-fit FFT buffers, Coulomb factors, compiled XLA temporaries, and vendor solver workspaces in cuSOLVERMp, ELPA, cuFFT, and hipFFT—add on top of resident arrays and can dominate jobs on small $\bk$-grids.

The reported device peak also measures active allocations inside the JAX device pool, whereas vendor tools such as `nvidia-smi` and NVML include reserved pool slabs and outside-pool contexts such as MPI, NCCL, or RCCL communicators, cuFFT plans, and HSA scratch. Because NVML answers a different question than the JAX pool peak, track both the device peak and per-node host high-water (`VmHWM` or `ru_maxrss`), and never infer that a smaller $P$ will fit simply by dividing a measured peak by card capacity.

## Local or distributed linear algebra {: #linalg }

Set `[expert]` [`linalg`](../drivers/gw/keywords.md#linalg) to `"local"` (the default) or `"distributed"`. Local solves assign whole $N_\mu \times N_\mu$ matrices to individual devices, whereas distributed solves shard each matrix across the $P$-device mesh via cuSOLVERMp on CUDA, ELPA on ROCm, or ScaLAPACK on CPU.

Setting `"local"` is a preference rather than a hard override. For a $W$ Dyson batch of $Q$ stored $\bq$-rows, local routing stages in rounds of at most $P$ parents and accounts for the face-tiled $V$, $\chi^0$, and $W$ stacks together with one whole parent ($V$, $\chi^0$, $W$) and one LU pair per rank:

$$
\frac{48\,Q N_\mu^2}{P} + 80\,N_\mu^2\ \text{bytes per GPU},
$$

plus provider workspace and active arrays. When local solves fit in the budget, they run—and are often faster when matrices are modest—while larger problems switch to distributed solves automatically. Eigensolves make the same fit-and-speed selection, and `gwjax.out` records the route actually used. On AMD ROCm, startup automatically disables XLA communicator splitting to keep ELPA's and XLA's RCCL groups from colliding, so Frontier runs need no extra flag.

## Reference runs on Perlmutter {: #examples }

These $G_0W_0$ benchmarks come from an **immutable historical snapshot from 23 October 2026**, pinned to commit [`2d2ca2f104`](https://github.com/jackmcarthur/lorrax/commit/2d2ca2f104a085876a573e8b1278a7874c479b98). Every run uses native full head corrections, default accuracy, and A100-80GB GPUs with the automatic `local` budget of 66.35 GB. Wall time is the GW `total run` time, which includes compilation but excludes preprocessing and queue wait. These rows document completed workloads rather than converged physical parameters or minimum GPU counts.

The downloadable archive preserves the legacy `[cohsex]` INI decks from that snapshot. LORRAX 1.0 still reads them—on current `main`, remove the retired `fermi_reference = mp1_fixed_n` line from the Fe deck—or converts them to TOML with `python -m common.deck_toml gw.in -o lorrax.toml`.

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

In the Si SOC and Al₂O₃ runs, the requested band sums were widened from 48 to 52 and from 144 to 154 to keep degenerate multiplets intact, and Al₂O₃ extends its dynamic $\Sigma$ frequency grid down to −24 eV to cover deep valence states. Both runs reached their device pool peaks during $\zeta$ fitting, with maximum host `ru_maxrss` of 2.43 GB per rank for Si SOC and 4.46 GB per rank for Al₂O₃.

The ferromagnetic bcc Fe benchmark pads 110 physical sum bands to 112 and 1099 physical centroids to 1100, evaluating bands 1–22 with a tangential $W$ model of 1099 poles per $\bq$ built from 35 frequency samples. Its post-startup active pool peak reached 33.43 GB per rank inside a 77.90 GB startup pool reservation, with host `VmHWM` at 5.53 GB per rank. That number does not prove a 40 GB card would fit, and the run retained the default `sigma_reads_past_w_support` warning.

The 80-atom Cr:Al₂O₃ case is Al₃₁CrO₄₈ with spin–orbit coupling, using 395 occupied spinor bands, 2370 sum bands, and 23,700 physical centroids (23,712 packed). Its explicit −75 to 2.75 eV $\Sigma$ window ran 831 quadrature nodes in 388.23 s and handled 3.02% GN invalid modes with `static_limit`. The device pool peaked at 52.89 GB per rank during $\zeta$ fitting—equal to **2.94 $G/P$** at $G/P = 17.99$ GB per rank—compared with 41.39 GB in screening and 44.85 GB in $\Sigma$, with host `VmHWM` at 15.97 GB per rank. Full qualifications are recorded in the [case notes](../assets/cluster-references/2026-10-23/cr_al2o3_80/case_notes.txt).

Because persistent compile caches had different warm and cold histories across these four rows, their wall times are not controlled cross-system speed comparisons.

Download the historical [ZIP input bundle](../assets/cluster-references/Lorrax_GPU_reference_inputs_2026-10-23.zip) and [reproduction notes](../assets/cluster-references/2026-10-23/README.txt), or inspect each case's input and manifest directly: Si [input](../assets/cluster-references/2026-10-23/si_soc/gw.in) and [manifest](../assets/cluster-references/2026-10-23/si_soc/manifest.json), Al₂O₃ [input](../assets/cluster-references/2026-10-23/al2o3_10/gw.in) and [manifest](../assets/cluster-references/2026-10-23/al2o3_10/manifest.json), Fe [input](../assets/cluster-references/2026-10-23/fe_8x8x8/gw.in) and [manifest](../assets/cluster-references/2026-10-23/fe_8x8x8/manifest.json), and Cr:Al₂O₃ [input](../assets/cluster-references/2026-10-23/cr_al2o3_80/gw.in) and [manifest](../assets/cluster-references/2026-10-23/cr_al2o3_80/manifest.json). Large wavefunction files remain in the NERSC archive listed in each manifest.
