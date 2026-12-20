# wfn_loader — ψ(G) loading behind one public API

`services/wfn_loader/` is the single entry point for reading a BerkeleyGW
`WFN.h5`: header metadata, G-vector and FFT-box index tables, and G-flat ψ(G)
(`load`, `load_process_local`, `bands`). It is independently installable
(src-layout; depends on `lxkit`, JAX, NumPy, h5py) and reaches collective I/O
only through `file_io.slab_io.SlabIO` — never direct FFI handles or targets.

Supported import spellings: `import wfn_loader` (after runtime startup or
`ffi._services.ensure_on_path()`) or `from file_io import WfnLoader` /
`WFNReader` (PEP 562 lazy alias to the exact same class object).
Importing `wfn_loader.loader` from outside fails `tools/lint/test_layering.py`.

## Reuse this for… (2D-mesh WFN load, FFT & charge density)

Copy these canonical 2D-mesh routines instead of writing a new loader, FFT, or
density loop:

| task | exact symbol | module | mesh sharding (`('x','y')`) | inputs → outputs |
|---|---|---|---|---|
| Load ψ(G) across 2D mesh (collective PHDF5) | `WfnLoader(path, mesh=mesh_xy).load(...)` | `wfn_loader` | `P(None, ('x','y'), None, None)` | `(bands=(b0,b1), k='ibz'\|'full_bz'\|IBZRows(...))` → `(n_k, nb_pad, ns, ngkmax)` c128 |
| Band-chunked ψ(G) sweep | `WfnLoader.bands(b0, b1, chunk=..., k=...)` | `wfn_loader` | `P(None, ('x','y'), None, None)` | yields `((bc_lo, bc_hi), psi_G)` |
| Process-local ψ(G) (k-partitioned loops) | `WfnLoader.load_process_local(...)` | `wfn_loader` | single local device (unpadded `nb`) | `(bands, k)` → `(n_k, nb, ns, ngkmax)` c128 (no collective) |
| Paired sphere↔box gather index & k-vectors | `wfn.box_index_dev(k=..., mesh=mesh_xy)`, `wfn.kvecs(k=...)` | `wfn_loader` | replicated `(n_k, ngkmax)` int32 | `k` → box-index array & paired fractional `k` |
| **Real-space charge/current/spin density `ρ(r)`** | `rho_from_wfns(...)` | `gw.qsgw_density` | in `P(None,('x','y'),None,None)` (+ opt `U` `P(None,'x','y')`); out replicated | `(psi_G, occ, kweights, mesh, box_index, fft_grid, cell_volume, spin_degeneracy, sym_perm=...)` → `ρ(r)` `(nx,ny,nz)` / `(4,nx,ny,nz)` / `(ns,ns,nx,ny,nz)` |
| **G-space charge density `ρ(G)` on FFT box** | `rho_r_to_G(rho_r, *, mesh=mesh_xy)` | `gw.qsgw_density` | replicated 3D FFT (`make_sharded_fftn_3d`, `norm='backward'`) | `rho_r` `(nx,ny,nz)` → `rho_G` `(nx,ny,nz)` c128 |
| **Hartree potential `V_H(r)` & `⟨mk\|V_H\|nk⟩`** | `hartree_potential_from_rho`, `direct_field_matrices`, `hartree_from_orbitals` | `gw.hartree`, `gw.qsgw_density` | `V_H(r)` replicated; `⟨m\|V_H\|n⟩` `P(None,'x','y')` (`return_sharded=True`) | `(rho_r, wfn, truncation_2d=...)` → `V_H(r)` Ry; `(wfn, sym, meta)` → `ExactHartreeMatrices` |
| **Band-window densities & q=0 feature metric** | `build_feature_metric_diagonal(...)` | `centroid.sampling_metric` | band-sharded via `rho_from_wfns(..., per_k=True)` | `(wfn, sym, left, right, gamma_mode, dist_mesh=mesh_xy, return_densities=...)` → `s(r)` (+ `(rho_L, rho_R)`) |
| **One-pass G-slot ψ(G) store + 2D centroid faces** | `load_parent_psi_G(...)` | `common.psi_G_store` | G-slot `P(None,None,None,('x','y'))`; faces `P(None,'x',None,'y')` & `P(None,None,'x','y')` | `(wfn, mesh_xy, meta, band_range, band_chunk, centroid_indices, ...)` → `ParentPsiG` (supports off-box `centroid_lattice`, `extra_centroid_families`, `on_chunk` Hartree hook) |
| **G-flat ψ → FFT box / r-space / centroids / r-chunks** | `to_box`, `to_rbox`, `to_rmu`, `to_rchunk`, `load_centroids_band_chunked` | `common.wfn_transforms` | preserves band sharding `P(None,('x','y'),None,...)`; `LocalFourierPlan` / `local_ifftn3` | `(psi_G, box_index, fft_grid, *, mesh=mesh_xy, ...)` → sharded box / r-space / centroid array |

### Minimal 2D-mesh WFN → `ρ(r)` → `ρ(G)` recipe

```python
from wfn_loader import WfnLoader
from gw.qsgw_density import rho_from_wfns, rho_r_to_G
from symmetry_maps import fft_grid_pullback_perm

with WfnLoader(wfn_path, mesh=mesh_xy) as wfn:
    nb_occ = wfn.physical_density_band_stop
    psi_G = wfn.load(bands=(0, nb_occ), k="ibz")                 # P(None, ('x','y'), None, None)
    bidx = wfn.box_index_dev(k="ibz", mesh=mesh_xy)
    occ = wfn.physical_density_occupations(k="ibz")[:, :nb_occ]
    sym_perm = fft_grid_pullback_perm(wfn.sym_matrices[:wfn.ntran], wfn.translations[:wfn.ntran], wfn.fft_grid)
    rho_r = rho_from_wfns(
        psi_G, occ, wfn.kweights / wfn.kweights.sum(),
        mesh=mesh_xy, box_index=bidx, fft_grid=wfn.fft_grid,
        cell_volume=float(wfn.cell_volume), spin_degeneracy=wfn.occupation_state_capacity,
        sym_perm=sym_perm,
    )
    rho_G = rho_r_to_G(rho_r, mesh=mesh_xy)                      # (nx, ny, nz) complex128
```

For rotated orbitals `U` at `P(None, 'x', 'y')`, pass `U=U` to `rho_from_wfns`
(automatically picks `g_split` all-to-all + local GEMM on active occupied bands
only, or `band_2d` when `U` is large). Never call `jnp.fft.*` in a stage kernel.

## API

| name | contract |
|---|---|
| `WfnLoader(path, *, mesh=None, backend='auto', qe_schema=None)` | Opens via `open_h5_settled` + `assert_committed`, resolves backend (§ Backends), binds `MfHeader` attrs, and runs the 2c TRS check. `qe_schema=None` discovers QE XML on first `symmetry()`/`resolve_qe_symmetry()`; an explicit path must authenticate or refuses. |
| `load(*, bands, k='full_bz', sharding=None, bispinor=False, bispinor_lift=None)` | Collective ψ(G): `(n_k, nb_padded, ns_out, ngkmax)` c128, band axis padded and sharded `P(None, ('x','y'), None, None)` at `P > 1`. Every rank requests the same window. `bispinor=True` **requires** an explicit `bispinor_lift` carrier (`common.four_current_model.resolve_four_current_representation`; `None` refuses); `bispinor=False` refuses non-`None` `bispinor_lift`. |
| `load_process_local(*, bands, k='full_bz', bispinor=False, bispinor_lift=None)` | Non-collective single-device `(n_k, b_hi - b_lo, ns_out, ngkmax)` c128, no band padding; ranks may request different `(bands, k)`. Same `bispinor_lift` rule. |
| `bands(b_lo, b_hi, *, chunk, k='full_bz', sharding=None, bispinor=False, bispinor_lift=None)` | Band-chunked iterator yielding `((bc_lo, bc_hi), psi)` via `load`. |
| `KSpec`, `IBZRows(rows)` | `'ibz'`, `'full_bz'`, explicit full-BZ index sequence, or `IBZRows(rows)` (raw file rows, no unfold). |
| `kvecs(k=...)`, `gvecs(k=..., cache=True)`, `ngk_valid(k=..., cache=True)` | Paired fractional `k` (`kpoints` raw, `SymMaps.unfolded_kpts` full-BZ), padded `(n_k, ngkmax, 3)` int32 Miller indices (pad slots hold FFT-box sentinel, never zeros), and valid lengths. Form `k+G` and Bloch phases from this pair only. |
| `box_index(k=..., cache=True)`, `box_index_dev(k=..., mesh=..., cache=True)` | Canonical `(n_k, ngkmax)` int32 sphere→box gather table (`common.gvec_fft_box.build_sphere_box_index`; pad slot `g` = `n_rtot + g`). Cached per `(k, fft_grid)` / `(k, id(mesh))`; `cache=False` bypasses host & device caches for bounded batches. |
| `full_k_parent_groups(full_k=None)` | Stable `O(n_k)` grouping of unique full-BZ rows by raw IBZ parent. |
| `unfold_parent_to_full_k(parent_psi, *, parent, full_k, bispinor=False, bispinor_lift=None)` | Applies canonical typed unitary/antiunitary action (+ optional 4c lift) to one already-loaded `(1, nb, ns, ngkmax)` parent row on device without re-reading. |
| `little_group_rows(parent)`, `unfold_parent_by_row(parent_psi, *, parent, row)` | Permitted stabilizer rows mapping raw `parent` onto itself, and `R ψ` + transformed `(ngk, 3)` Miller indices for one stabilizer row. |
| `full_k_box_index_one_dev(full_k)`, `ibz_box_index_one_dev(parent)` | Single-row `(1, ngkmax)` replicated sphere index built on device from the cached 1-parent G row (strict 1-k streams). |
| `symmetry()`, `resolve_qe_symmetry()`, `spinorbit` | Cached `SymMaps` (consumes `trs_holds`), authenticated `QESymmetryBinding` (or `None` + `qe_symmetry_diagnostic`), and QE `<spinorbit>` bool. |
| `trs_holds`, `trs_reference` (`density_symmetry` alias) | Automatic 2c TRS verdict and `DensitySymmetryReport`. |
| `occupations_are_exact_integer`, `occupation_state_capacity`, `physical_density_band_stop`, `physical_density_occupations(*, k)`, `num_electrons` | Exact-integer occupation test, electrons per unit occupation (`2/(nspin·nspinor)`), exclusive nonzero-occupation band stop, `(n_k, nb)` physical-density occupations, and electron count. |
| `adopt_mesh(mesh)` | Late mesh binding for auto-picked eager loaders (e.g. `kmeans_cli`); re-runs backend pick and may raise. |
| `release_read_staging()`, `sync_read_staging()` (static) | Releases collective `SlabIO` read staging buffer; `sync_read_staging()` drains in-flight native HDF5 ops (`quiesce_pending_io`) before direct h5py reads. |
| `close()`, context manager | Releases h5py and `SlabIO` handles and propagates close errors (destructor logs only). |
| Header surface, `path`, `kpt_starts`, `get_gvec_nk(ik)` | `MfHeader` attrs (`nkpts`, `nbands`, `nspinor`, `kgrid`, `fft_grid`, `bvec`, `blat`, `cell_volume`, `sym_matrices`, `translations`, …) + `nelec`, `vbm`, `cbm`, `efermi`, `atom_crys`; `get_gvec_nk(ik)` returns one unpadded `(ngk, 3)` raw row (1-slot cache). |
| `WfnProvenance`, `read_wfn_provenance(path)` | Header-only identity & occupation view; reads no G or ψ payload. |
| `uniform_band_windows(b_lo, b_hi, width)` | Fixed-width `(lo, mask)` band windows whose final window overlaps with a 0/1 mask so consumers compile one FFT shape. |

`kweights` is validated only for shape `(nkpts,)`, finiteness, nonnegativity, and
positive sum; IBZ-vs-full-BZ quadrature interpretation belongs to consumers
(`centroid.sampling_metric.full_k_quadrature_weights`).

## Contract

- **Padding is a conjunction.** Band pad rows and G pad slots of ψ are exact
  zero, and G pad slots of `gvecs` hold the Nyquist-corner sentinel (enforced by
  `common.gvec_fft_box.pad_gvecs_to_sentinel`, `_refuse_sentinel_collision`, and
  `refuse_nyquist_slots`). Consumers still carry
  `ngk_valid`.
- **Backends are bit-identical** (`np.array_equal`, zero tolerance) on all legs
  and hostile geometries — the only reason `LORRAX_WFN_BACKEND`
  ([`env_vars.md`](../reference/env_vars.md)) is safe to expose.
- **Refusals:**
  - `backend='phdf5_host'` is deleted and refuses; unknown backend refuses.
  - `backend='phdf5'` without `mesh` refuses.
  - `backend='auto'` at `P > 1` with a mesh and no PHDF5 union-read handler on
    that mesh's platform refuses (naming `LORRAX_WFN_BACKEND=eager`), never
    silently demotes.
  - `flavor != 2` (real WFN) and `nspin != 1` refuse at construction before any
    coefficient slice (`nspinor` may be 1 or 2).
  - `bispinor=True` with `nspinor != 2` or `bispinor_lift=None` refuses.
- **Time reversal & QE schema discovery:** Constructor resolves the 2c TRS
  verdict (`trs_holds`) via QE schema + occupied-subspace guard and passes it
  to `SymMaps` ([`symmetry_maps`](symmetry_maps.md#contract)). Bounded
  `discover_qe_schema_paths` searches beside the WFN (and `qp_wfn_source` for
  `WFN_qp.h5`, up to 2 parents); missing schema is a warning + conservative
  all-spatial fallback (2c TRS off), not a refusal.
- **Parent/star streaming holds one k:** `full_k_parent_groups` +
  `unfold_parent_to_full_k` keeps `O(1)` parent G-row residency across band
  tiles and skips phase kernels when translations are zero.
- **Dynamic attributes allowed:** callers attach optional `grid_rho` read by
  `gw.kin_ion_io` and `psp.get_onebody_mtxels`, so `WfnLoader` must not define
  `__slots__` or strict `__setattr__`.

## Backends

| backend | transport | picked by `auto` when |
|---|---|---|
| `eager` | per-rank h5py read of this rank's band block + host unfold (`_eager_build_process_local` at `P > 1`) | no mesh, `P == 1`, or `LORRAX_WFN_BACKEND=eager` |
| `phdf5` | `SlabIO.read_slabs` (inside `prechecked_ro_open` to skip redundant commit reopen) via independent MPI-IO over band-block windows ([slab_io tuning](../architecture/slab_io.md#tuning)), on-device unfold | `P > 1`, 2-D mesh, and PHDF5 union-read handler present on the mesh's platform (CUDA, ROCm, or CPU) |

Backend probing touches only the mesh's own platform. Per-rank band clamping
(`max(0, min(slab, logical - offset))`) lives strictly in
`file_io._slab_io_ffi._derive_window_counts` → `_derive_valid_shape`. One
union `read_slabs` beats `n` separate `read_slab` calls across large IBZ k
grids.

## Antipatterns

- **Duplicating band-clamp arithmetic** outside `_derive_window_counts`.
- **Consuming `gvecs()` without `ngk_valid()`.**
- **Looping `n × read_slab`** instead of `SlabIO.read_slabs`.
- **Touching `ffi.io` or PHDF5 targets** inside `wfn_loader` or its consumers.
- **`jax.device_put(np_array, multi_process_sharding)`** in loaders (triggers
  hidden `assert_equal` all-gather); use `device_put_process_local`.
- **Re-writing a WFN→FFT→density loop** instead of calling
  `gw.qsgw_density.rho_from_wfns` + `rho_r_to_G` or `common.psi_G_store.load_parent_psi_G`.
- **Private spellings** (`._filename`, `._ensure_sym()`, `._kpt_starts`) instead
  of `path`, `symmetry()`, `kpt_starts`, or adding `__slots__` to `WfnLoader`.

## Bounded raw-G metadata and host/native ordering

Raw `wfns/gvecs` stays file-backed: `get_gvec_nk(parent)` retains a 1-slot
host cache cleared on close (repeated band tiles of one parent do one G read).
TRS stamp hashing streams raw G vectors in `<= 8 MiB` slices with identical
SHA-256 bytes to an eager array. Detached `SymMaps` remains usable after
`close()`.

`WfnLoader.sync_read_staging()` drains already-posted native HDF5 reads/writes
(`quiesce_pending_io`) without initializing a transport/communicator or
issuing an MPI collective. Constructor, provenance, eager-read, QE-attr, and
close entry points call it before direct h5py access on the single host
submission thread.
