# Developer reference

The standalone services and compute kernels LORRAX is built on, documented for contributors adding new physics or backends.
{: .page-summary }

LORRAX's drivers are thin layers over seven independently installable **services** in `services/<name>/src/<name>/` and compiled/JAX **compute kernels** in `src/ffi/` and `src/common/`. Each service exposes a single top-level API with no dependency on GW or BSE drivers, so new excited-state methods (electron–phonon self-energies, forces, vertex corrections) can compose them directly.
{: .lead }

## Architecture map {: #map }

| Stage of a GW/BSE workflow | Service or kernel |
|---|---|
| Read $\psi_{n\bk}$ from `WFN.h5`, sharded over the device mesh | [wfn_loader](wfn_loader.md) |
| Map the irreducible wedge to the full Brillouin zone; rotate wavefunctions and ISDF operators | [symmetry_maps](symmetry_maps.md) |
| Bare Coulomb $v(\bq+\bG)$ with 0D/2D/3D truncation and $\bq\to0$ cell averages | [vcoul](vcoul.md) |
| Read the ISDF interpolating vectors $\zeta_{\bq\mu}(\bG)$ from `zeta_q.h5` | [zeta_loader](zeta_loader.md) |
| Time and frequency quadrature nodes for $\chi^0$, $W$, and $\Sigma$ | [minimax](minimax.md) |
| Centroid $G$ GEMMs, $\chi^0$/$\Sigma$ k-convolutions, BSE $W$ kernel, band projections, little-group projection | [Kernels](kernels.md) |
| Distributed and local eigensolvers, polar factor, Cholesky, LU, and GEMM on the device mesh | [distrib_la](distrib_la.md) |
| Platform and library probing, environment gates, placement, collective wrappers, memory model | [lxkit](lxkit.md) |

## Conventions {: #conventions }

- **Top-level imports only.** Each service's public contract is its `__all__` at package root; importing `service.submodule` from outside fails `tools/lint/test_layering.py`.
- **Units.** Internal APIs use Rydberg for energy, $\text{Ry}^{-1}$ for time, and bohr for length unless a page specifies otherwise. Drivers convert eV inputs at parse time.
- **Mesh and sharding.** Device arrays use a 2-D `jax.sharding.Mesh` with axes `('x', 'y')` and are described by a `PartitionSpec` on that mesh; host NumPy arrays are noted explicitly.
- **Errors and environment dials.** Invalid inputs raise `ValueError`, `RuntimeError`, or a service-specific exception (such as `MinimaxRefusal`); runtime guardrails frequently prefix messages with `GATE <name>:` explaining what failed and how to fix it. Rank-local native capability toggles (currently `LORRAX_BANDS_GEMM_FFI`) go through `lxkit.Gate`; other environment variables are documented on each page.

## Physics background {: #background }

Derivations are in the Theory section: [ISDF and V(q)](../theory/isdf.md), [Time–frequency transforms](../theory/time-frequency.md), [Symmetry](../theory/symmetry.md), and [The q → 0 head](../theory/q0-head.md).
