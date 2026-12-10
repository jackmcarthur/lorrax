---
driver: nscf
page: deps
---

# Dependencies

`psp.run_nscf` Upstream inputs, downstream consumers, caches, and runtime behavior.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="deps"></div>

## Position in the workflow {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`<prefix>.save`, `*.upf`
:   QE `pw.x` SCF (HDF5) + pseudopotentials

Reference `WFN.h5`
:   Optional (`--ref_wfn`)

</div>

<div markdown>

#### Read by

`centroids`, `gw`
:   `WFN.h5`

`dipole`, `kin-ion`
:   `WFN.h5` + `*.upf`

</div>

</div>

Downstream utilities look for a matching QE `data-file-schema.xml` in the `WFN.h5` directory or two parent levels up (matching $\bk$-points and symmetry operations). Because `run_nscf` writes no XML schema, an SCF `.save` matches only on the same $\bk$-grid; otherwise downstream reports emit a symmetry-provenance warning, and `dipole`/`kin-ion` stop with an error on fully relativistic `nspinor = 2` runs (use QE `nscf` + `pw2bgw.x` in that case).

## Caches {: #caches }

!!! cache "`$SCRATCH/.cache/lorrax/jax_compile/<namespace>/np<P>`"
    **Reused when** the JAX persistent compile cache is enabled (default) and the lowered program, flags, `jaxlib`, and backend match; Davidson compiles once per run for the padded $\bG$-sphere. Set `ISDF_JAX_CACHE_DIR` to move it, or empty to disable.

## Runtime {: #runtime }

- Runtime bootstrap initializes `jax.distributed` before importing JAX (CPU fallback if no GPU is available) and assigns $\bk$-points round-robin in lockstep across ranks so compiled kernels match.
- An all-gather collects eigenpairs across ranks (memory scales linearly with rank count), and rank 0 writes HDF5 serially.
- Requires the patched `jax_xc` PBE kernels and native LORRAX FFI libraries; see [Installation](../../using/installation.md).
