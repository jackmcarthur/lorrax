---
driver: nscf
page: deps
---

# Dependencies

`lorrax nscf` (`psp.run_nscf`) Upstream inputs, downstream consumers, caches, and runtime behavior.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="deps"></div>

## Position in the workflow {: #chain }

<div class="updown" markdown>

<div markdown>

#### Reads, produced by

`<prefix>.save`, `*.upf`
:   QE `pw.x` SCF (HDF5) and pseudopotentials

Reference `WFN.h5`
:   Optional (`--ref_wfn`)

</div>

<div markdown>

#### Read by

[`lorrax interp-points`](../../utilities/centroids.md), [`lorrax gw`](../gw/index.md)
:   `WFN.h5`

[`lorrax onebody`](../../utilities/kin-ion.md)
:   `WFN.h5` and `*.upf`

</div>

</div>

Downstream utilities look for a matching Quantum ESPRESSO `data-file-schema.xml` in the `WFN.h5` directory or up to two parent directories above it, binding the schema only when its $\bk$-points and symmetry operations agree with `WFN.h5`. Because `lorrax nscf` writes no XML schema, an SCF `.save` directory matches only when the SCF ran on the same $\bk$-grid. Without a matching schema:

- the time-reversal type of each symmetry operation cannot be verified, so downstream run reports log a symmetry-provenance warning;
- on fully relativistic spin–orbit runs with `nspinor = 2`, `lorrax onebody` stops with an error because `WFN.h5` does not record QE's `lspinorb` flag (use QE `nscf` + [`lorrax qe2wfn`](../../utilities/qe2wfn.md) instead).

## Caches {: #caches }

!!! cache "`$LORRAX_CACHE_ROOT/jax_compile/<namespace>/np<P>`"
    **Reused when** the JAX persistent compile cache is enabled (default) and the compiled program, flags, `jaxlib`, and backend match; Davidson compiles once per run for the padded $\bG$-sphere. Set `ISDF_JAX_CACHE_DIR` to move the cache, or set it empty to disable caching ([Environment](../../using/environment.md#isdf_jax_cache_dir)).

## Runtime {: #runtime }

- Irreducible $\bk$-points are distributed round-robin across MPI ranks on GPUs, falling back to CPU automatically if no GPU backend is available.
- Solved eigenpairs are gathered to rank 0 for sequential HDF5 output, so host memory during the gather scales with the number of ranks.
- Running `lorrax nscf` requires the patched `jax_xc` PBE kernels and LORRAX's native FFI libraries; see [Installation](../../using/installation.md).
