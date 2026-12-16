# Running on clusters

How many GPUs a calculation needs: job rules, per-GPU budgets, $N_q^0$ workspace scaling and three-tier spill, memory estimates, and real Perlmutter runs.
{: .page-summary }

## Job rules {: #rules }

LORRAX enforces three basic layout rules across all cluster jobs. First, launch one MPI rank per device on a perfect-square device mesh: $P = p^2 = 1, 4, 9, 16, 25, 36, \dots$. Any non-square count stops at startup and reports the two nearest valid squares—for example, 32 GPUs on 8 Perlmutter nodes is invalid, whereas 36 GPUs on 9 nodes is valid.

Second, every rank in a job must use the same GPU model and memory capacity, or startup stops with an error. On Perlmutter multi-node jobs, request `-C 'gpu&hbm40g'` or `-C 'gpu&hbm80g'` explicitly so Slurm does not mix memory classes.

Third, multi-node jobs must write to a shared filesystem mounted on every node, such as `$SCRATCH` or CFS for small files, keeping `tmp/` on striped Lustre `$SCRATCH`. Pointing a multi-node job at node-local storage such as `/tmp` or local NVMe stops with an error on the first collective write. Machine-specific launch lines are collected on [Installation](installation.md#routes).

## The memory budget {: #budget }

Stage planners share a single per-device memory budget, reported in decimal GB throughout this page. Leave `[expert]` [`memory_per_device_gb`](../drivers/gw/keywords.md#memory_per_device_gb) at `0` so LORRAX auto-detects the live hardware budget; setting a positive value can only lower it.

| Device | Automatic planning budget | After lazy cuSOLVERMp context opens |
|---|---:|---:|
| A100-40GB | 31.6 GB | 28.7 GB |
| A100-80GB | 66.4 GB | 63.4 GB |
| MI250X GCD (Frontier) | 49.0 GB | 49.0 GB |

These rounded planning figures assume default outside-pool allowances; always check the resolved budget printed under `MEMORY PLAN` in `gw.out`. On CPUs, the budget starts from node memory divided across the node's ranks. Adding ranks on a single CPU node divides distributed arrays, but each rank also adds its own Python and JAX runtime, compiled programs, and host staging buffers, so watch the combined node usage alongside the largest rank.

Inspect `MEMORY PLAN`, `TIMING`, pool and host peaks, the `ISDF μ-batch plan`, and any `memory over budget` warnings in `gw.out`; setting `[system] verbose = true` prints detailed per-stage memory breakdowns. Because planners widen batches to use available headroom, an observed peak is not the minimum memory required by that input. If no route fits inside the budget, the planner warns and picks the lowest-memory route available, whereas a compiled executable larger than device memory stops before execution.

## $N_q^0$ workspace scaling and three-tier spill {: #workspace-heuristics }

LORRAX separates **what is required to fit** from **what makes a run faster**:

- **Hard workspace floor ($N_q^0$):** Dense ISDF, screening, and downfold stages stream one momentum $\bq$ at a time onto a single 2D face of size $M = 16\,n_s^2\,N_\mu^2 / P$ bytes per rank, while pair and time-space convolutions ($\chi^0$, $\Sigma^c$, $\Sigma^x$) split into 2D $(\mu_b, \nu_c)$ sub-tiles. Your minimum GPU memory—and, in Tier 3, host RAM—is set by one 2D tile (`3–4 M`), scaling as **$N_q^0$** (independent of the number of $\bq$-points). Adding $\bk$- or $\bq$-points grows wall time and scratch disk, not the workspace floor.
- **Extra memory buys speed, not different physics:** Above that tile floor, extra GPU HBM or host RAM keeps hot tensors resident and widens tiles to cut PCIe and disk traffic while producing bit-identical answers.

Every large $N_q$-indexed intermediate moves automatically across **three residency tiers** with zero user switches:

1. **Tier 1 (GPU-resident):** Small and moderate cells keep $\psi(\bG)$, $C_\bq$, $B_\bq$, $V_\bq$, $\chi^0$, $W$, and poles in GPU HBM with zero host or disk spill overhead.
2. **Tier 2 (Host-staged):** When $N_q$-indexed tensors outgrow HBM, LORRAX spills them to host RAM (`QHostSpill`) and streams 1-$\bq$ faces and sub-tiles across PCIe in bounded $\le 256\text{–}512\ \text{MiB}$ strips.
3. **Tier 3 (Rank-local disk scratch, $N_q^0$ host RAM):** When host RAM would also fill—such as dense $\bk$-grids or large supercells on 251 GiB Perlmutter nodes—`QDiskSpill`, `ZDiskSpill`, and `DiskPoleSource` automatically spill to unlinked rank-local scratch files (leaving zero orphan files if a job is killed). Override automatic selection only for debugging with [`LORRAX_TIER_PIN`](environment.md#lorrax_tier_pin), [`LORRAX_DISK_Q_SPILL`](environment.md#lorrax_disk_q_spill), or [`LORRAX_DISK_POLES`](environment.md#lorrax_disk_poles).

Keep these **five $N_q^0$ workspace rules** in mind when sizing a run:

1. **One $\bq$ on GPU; tile floor is $N_q^0$.** Dense ISDF, screening, and downfold stream one $\bq$ at a time (`3–4 M` where $M = 16\,N_\mu^2 / P$), so GPU workspace scales as $N_q^0$—one 2D face sets the hard floor, and extra memory only buys speed.
2. **Three-tier spill, zero silent OOM.** Large intermediates automatically spill GPU HBM → host RAM → rank-local disk scratch (`QDiskSpill` / `DiskPoleSource`) with bit-exact results; smaller jobs stay GPU- or host-resident at zero disk cost.
3. **One `psi_face`, never two.** On square non-bispinor meshes, GW and downfold keep strictly `1× psi_face` resident and derive transposed slices on demand, halving wavefunction memory.
4. **Tile-bounded transfers (~1 GiB inner tiles, 256 MiB strips per rank).** Dense analytic inner tiles cap around `1 GiB`, and H2D/D2H transfers, `WFN.h5` slabs, and collective payloads chunk into `256 MiB` strips—never staging monolithic $N_q \cdot M$ or $N_\bG \cdot N_\mu$ slabs on GPU or pinning multi-GB host buffers.
5. **Square meshes ($P = p^2$), and `tmp/zeta.h5` is skipped by default.** Use square GPU grids ($P = 1, 4, 9, 16, 25, \dots$). Because `[gw] write_zeta` defaults to `false`, LORRAX skips writing `tmp/zeta.h5`—saving roughly **0.4–5 TB** of scratch disk on large supercells—while GW restarts, `lorrax downfold`, `lorrax bse` (including `kgrid_fine`), `lorrax exciton-bands` (all `--vq-mode` routes), and TD-aGW all read `tmp/interactions.h5` directly (with embedded `W0_lr_bare`, 2D-slab `zeta_vq_lr`, and fit metadata). Enable `write_zeta = true` only when exporting plane-wave `epsmat.h5`/`bsemat.h5` to BerkeleyGW (or backfill it cheaply afterward via `restart = true`, `write_zeta = true`, `frequency_dependence = "hf"`).

### Measured single-node tier overhead (Perlmutter, 4 × A100-80GB) {: #tier-overhead }

The table below compares warm-cache (`0.00 s` compile) compute wall times—excluding fixed MPI/Python startup—across forced residency tiers on a single Perlmutter GPU node (4 × A100-80GB, GN-PPM `G0W0`). Every spilled run agrees with Tier 1 to **`0.0 eV`** (`max |ΔE_QP| = 0.0` in `eqp1.dat`):

| System | Tier | Compute wall | Relative to Tier 1 | Screening / $\Sigma$ wall | Screening / $\Sigma$ GPU peak | Max $\|\Delta E_{\mathrm{QP}}\|$ |
|---|---|---:|---:|---:|---:|---:|
| Si SOC, 4×4×4 (52 bands, $N_\mu = 528$) | Tier 1 (GPU) | 16.24 s | 1.00× | 1.98 s / 4.92 s | 0.18 / 0.12 GB | — |
| Si SOC, 4×4×4 (52 bands, $N_\mu = 528$) | Tier 2 (Host) | 21.59 s | 1.33× | 2.09 s / 10.18 s | 0.16 / 0.12 GB | 0.0 eV |
| Si SOC, 4×4×4 (52 bands, $N_\mu = 528$) | Tier 3 (Disk) | 15.66 s | 0.96× | 2.27 s / 5.03 s | 0.16 / 0.12 GB | 0.0 eV |
| 4×4 MoS₂ supercell, 48 atoms, 3×3×1 (1,113 bands, $N_\mu = 9{,}920$) | Tier 1 (GPU) | 58.07 s | 1.00× | 5.94 s / 19.04 s | 13.14 / 5.06 GB | — |
| 4×4 MoS₂ supercell, 48 atoms, 3×3×1 (1,113 bands, $N_\mu = 9{,}920$) | Tier 2 (Host) | 67.29 s | 1.16× | 12.05 s / 22.33 s | 10.39 / 3.64 GB | 0.0 eV |

On the 48-atom MoS₂ supercell ($N_\mu = 9{,}920$), streaming $N_q$-indexed screening and self-energy tensors through host RAM (Tier 2) adds only **16%** to total compute time while cutting Screening and $\Sigma$ GPU memory peaks by 21–28% and producing bit-identical quasiparticle energies. Note that Tier-3 spills above `256 MiB` require striped disk scratch (`$SCRATCH` on Perlmutter); pointing a large Tier-3 spill at RAM-backed `/tmp` stops cleanly (`GATE rank_local_scratch_on_tmpfs`) rather than risking a node OOM.

## How many processors? {: #how-many }

Use [`lorrax interp-points`](../utilities/centroids.md) (or `[gw] restart = "do_preprocessing"`) with its defaults `n_points = "auto"` and `refine = "auto"`. Off-grid Coulomb refinement typically needs 32–56% fewer points than the conservative unrefined estimate $N_\mu \approx 4(L^{1/3} + B^{1/3})^3$ discussed in [ISDF accuracy](../theory/isdf.md#isdf-accuracy). Because storage pads the physical point count to align with the device mesh, base memory estimates on the **packed** point extent.

On a $p \times p$ mesh ($P = p^2$), one 2D sharded `complex128` operator face is

$$
M = \frac{16\,n_s^2\,N_\mu^2}{P}\quad\text{bytes per rank},
$$

and one full-zone Green's function across all $N_k$ points of the **full** $\bk$-grid is $G / P = N_k M$, where $n_s$ is $1$ for scalar, $2$ for spinor, or $4$ for bispinor wavefunctions.

- **Hard GPU floor ($N_q^0$):** Size $P$ so that `4 M` (donated distributed `eigh`) plus `1×` resident parent orbitals $F_1 = 16\,n_{\mathrm{par}} n_s N_\mu N_b / P$ comfortably fits inside your per-GPU budget $B$ (on tight runs, $F_1$ is even vacated to host/disk across dense `eigh` and Dyson solves).
- **Tier-1 GPU-resident rule of thumb:** For small and moderate cells where you want every $\bq$-point to stay on GPU without host or disk streaming, **$3G/P$** remains a quick starting estimate—not a hard requirement.

For runs with many bands, check the wavefunction storage as well: on square non-bispinor meshes GW keeps `1× psi_nmu` ($F_1$, scaling as $1/P$), whereas bispinor and TD-aGW routes retain both faces ($2 F_1$). Unsplit contractions that hold complete bands along one centroid axis scale as $1/\sqrt{P}$ until 2D $(\mu_b, \nu_c)$ sub-tiling engages automatically above `0.84 B`.

### Resident memory vs. measured peaks {: #resident-memory }

Resident arrays (`1× psi_nmu`, active faces of $V$, $W$, or $G$) do not equal total process memory. Streamed tiles and workspaces—including $\zeta$-fit FFT buffers, Coulomb factors, compiled XLA temporaries, and vendor solver workspaces in cuSOLVERMp, ELPA, cuFFT, and hipFFT—add on top of resident arrays and can dominate jobs on small $\bk$-grids.

The reported device peak measures active allocations inside the JAX device pool, whereas vendor tools such as `nvidia-smi` and NVML include reserved pool slabs and outside-pool contexts such as MPI, NCCL, or RCCL communicators, cuFFT plans, and HSA scratch. Because NVML answers a different question than the JAX pool peak, track both the device peak and per-node host high-water (`VmHWM` or `ru_maxrss`), and never assume a smaller $P$ will fit simply by dividing a measured peak by card capacity.

## Automatic local and distributed linear algebra {: #linalg }

LORRAX selects between local and distributed dense linear algebra automatically from live device headroom—there is no manual dense-LA deck switch. Local solves assign whole $N_\mu \times N_\mu$ matrices to individual devices, whereas distributed solves shard each matrix one $\bq$ at a time across the $P$-device mesh via cuSOLVERMp on CUDA (with lazy context accounting, donated in-place workspaces, and relabeled LU blocks capped at `mb <= 1020`, below cuSOLVERMp 0.9.1's `1024` workspace cliff), ELPA on ROCm, or ScaLAPACK on CPU.

For a $W$ Dyson batch of $Q$ stored $\bq$-rows, local routing stages in rounds of at most $P$ parents and accounts for the face-tiled $V$, $\chi^0$, and $W$ stacks together with one whole parent ($V$, $\chi^0$, $W$) and one LU pair per rank:

$$
\frac{48\,Q N_\mu^2}{P} + 80\,N_\mu^2\ \text{bytes per GPU},
$$

plus provider workspace and active arrays. When local solves fit in the budget, they run—and are often faster when matrices are modest—while larger problems switch to 1-$\bq$ distributed solves automatically. Eigensolves make the same fit-and-speed selection, and `gw.out` records the route actually used. On AMD ROCm, startup automatically disables XLA communicator splitting to keep ELPA's and XLA's RCCL groups from colliding, so Frontier runs need no extra flag.

## Reference runs on Perlmutter {: #examples }

These $G_0W_0$ benchmarks come from an **immutable historical snapshot from 23 October 2026**, pinned to commit [`2d2ca2f104`](https://github.com/jackmcarthur/lorrax/commit/2d2ca2f104a085876a573e8b1278a7874c479b98). Every run uses native full head corrections, default accuracy, and A100-80GB GPUs with the automatic local budget of 66.35 GB. Wall time is the GW `total run` time, which includes compilation but excludes preprocessing and queue wait. These rows document completed workloads rather than converged physical parameters or minimum GPU counts.

The downloadable archive preserves the legacy `[cohsex]` INI decks from that snapshot. To run those decks on LORRAX 1.0, replace any retired legacy aliases (such as `fermi_reference`, `nband`, or `do_G0` — see [retired keys](../drivers/gw/keywords.md#retired)) or convert them to TOML with `lorrax migrate gw.in -o lorrax.toml`.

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

The ferromagnetic bcc Fe benchmark pads 110 physical sum bands to 112 and 1099 physical points to 1100, evaluating bands 1–22 with a tangential $W$ model of 1099 poles per $\bq$ built from 35 frequency samples. Its post-startup active pool peak reached 33.43 GB per rank inside a 77.90 GB startup pool reservation, with host `VmHWM` at 5.53 GB per rank. That number does not prove a 40 GB card would fit, and the run retained the default `sigma_reads_past_w_support` warning.

The 80-atom Cr:Al₂O₃ case is Al₃₁CrO₄₈ with spin–orbit coupling, using 395 occupied spinor bands, 2370 sum bands, and 23,700 physical points (23,712 packed). Its explicit −75 to 2.75 eV $\Sigma$ window ran 831 quadrature nodes in 388.23 s and handled 3.02% GN invalid modes with `static_limit`. The device pool peaked at 52.89 GB per rank during $\zeta$ fitting—equal to **2.94 $G/P$** at $G/P = 17.99$ GB per rank—compared with 41.39 GB in screening and 44.85 GB in $\Sigma$, with host `VmHWM` at 15.97 GB per rank. Full qualifications are recorded in the [case notes](../assets/cluster-references/2026-10-23/cr_al2o3_80/case_notes.txt).

Because persistent compile caches had different warm and cold histories across these four rows, their wall times are not controlled cross-system speed comparisons.

Download the historical [ZIP input bundle](../assets/cluster-references/Lorrax_GPU_reference_inputs_2026-10-23.zip) and [reproduction notes](../assets/cluster-references/2026-10-23/README.txt), or inspect each case's input and manifest directly: Si [input](../assets/cluster-references/2026-10-23/si_soc/gw.in) and [manifest](../assets/cluster-references/2026-10-23/si_soc/manifest.json), Al₂O₃ [input](../assets/cluster-references/2026-10-23/al2o3_10/gw.in) and [manifest](../assets/cluster-references/2026-10-23/al2o3_10/manifest.json), Fe [input](../assets/cluster-references/2026-10-23/fe_8x8x8/gw.in) and [manifest](../assets/cluster-references/2026-10-23/fe_8x8x8/manifest.json), and Cr:Al₂O₃ [input](../assets/cluster-references/2026-10-23/cr_al2o3_80/gw.in) and [manifest](../assets/cluster-references/2026-10-23/cr_al2o3_80/manifest.json). Large wavefunction files remain in the NERSC archive listed in each manifest.
