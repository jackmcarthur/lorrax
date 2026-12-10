# wfn_loader

`import wfn_loader` Reader for BerkeleyGW `WFN.h5`: mean-field header, per-k G tables, and plane-wave coefficients $\psi_{n\bk}(\bG)$ on the full k grid sharded over bands.
{: .page-summary }

`WfnLoader` reads `WFN.h5` and returns `(n_k, n_b, n_spinor, ngkmax)` `complex128` plane-wave coefficients sharded over bands on the `('x', 'y')` mesh (or process-locally), unfolding non-stored full-BZ k points on the fly via [`symmetry_maps`](symmetry_maps.md) ([Symmetry §3.1](../theory/symmetry.md#sym-psi-pw)). It also provides paired k/G/FFT-box tables, occupation metadata, and the measured time-reversal verdict.
{: .lead }

<div class="glance" markdown>

Import
:   `import wfn_loader` (top-level names only) or `from file_io import WfnLoader`. Direct-library callers run `runtime.source_closure.ensure_source_closure()` first (`ffi._services.ensure_on_path()` is a compatibility delegate).

Depends on
:   `lxkit`, JAX, NumPy, `h5py`, [`symmetry_maps`](symmetry_maps.md); LORRAX's `file_io.slab_io` and `file_io.commit_state` at call time.

Devices
:   `load` returns global `jax.Array` sharded on `('x', 'y')`; `load_process_local` returns single-device array; headers and index tables are host NumPy.

Used by
:   `common.psi_G_store`, `common.wfn_transforms`, GW, BSE, `file_io`, `psp`, `centroid` ([below](#used-by))

</div>

## WfnLoader {: #wfnloader }

```python
WfnLoader(path, *, mesh=None, backend="auto", qe_schema=None)
```

| Argument | Meaning |
|---|---|
| `path` | `WFN.h5` (requires `flavor == 2` complex, `nspin == 1`, `nspinor` in `{1, 2}`) |
| `mesh` | 2-D `('x', 'y')` mesh or `None` (bind later via `adopt_mesh`) |
| `backend` | `"auto"`, `"eager"` (per-rank h5py), or `"phdf5"` (collective MPI-IO; requires a mesh) |
| `qe_schema` | optional path to QE `data-file-schema.xml` (`None` searches near `WFN.h5`; explicit mismatch raises) |

On a multi-process mesh, rank 0 opens the file with Lustre settle retries (`open_h5_settled`), checks commit state (`assert_committed`), and broadcasts header metadata via `rank0_read_payload` to avoid an MDS storm. Construction validates `flavor`/`nspin`/backend and runs the cached two-component time-reversal check ([Symmetry §2](../theory/symmetry.md#sym-trs)). Use `with WfnLoader(...) as w:` or call `close()` explicitly: `__del__` closes only the rank-local h5py handle and emits a `ResourceWarning` if a collective `SlabIO` handle was left open (it never triggers a collective MPI-IO close during GC).

### Header attributes {: #header }

Every `mf_header` field is bound directly: `nkpts`, `nbands`, `nspinor`, `nspin`, `ngkmax`, `ntran`; `kgrid`, `shift`, `fft_grid`; `kpoints (nkpts, 3)`, `kweights (nkpts,)` (per stored row, not spread over stars); `ngk`, `ifmin`, `ifmax`; `energies`/`occs (nspin, nkpts, nbands)` (Ry); `ecutwfc`, `ecutrho` (Ry); `avec`/`alat`/`adot` (bohr), `bvec`/`blat`/`bdot` (Cartesian $\text{bohr}^{-1}$ is `blat * bvec`), `cell_volume` ($\text{bohr}^3$); `sym_matrices`, `translations` (`tnp = 2*pi*tau`); `atom_types`, `atom_positions`, `atom_crys`. Derived attributes: `nelec`, `vbm`, `cbm`, `efermi` (Ry), `num_electrons`, `path`, `kpt_starts`, `backend`.

### Loading $\psi$ {: #load }

```python
loader.load(*, bands, k="full_bz", sharding=None, bispinor=False, bispinor_lift=None) -> jax.Array
loader.load_process_local(*, bands, k="full_bz", bispinor=False, bispinor_lift=None) -> jax.Array
loader.bands(b_lo, b_hi, *, chunk, k="full_bz", sharding=None, bispinor=False, bispinor_lift=None)
```

- `bands`: half-open `(b_lo, b_hi)` inside `[0, nbands)`.
- `k`: a [`KSpec`](#kspec).
- `sharding`: default `P(None, ('x', 'y'), None, None)` on multi-device meshes, replicated otherwise.
- `bispinor=True`: requires `nspinor == 2` and explicit `bispinor_lift` (`"raw"` for $\psi_S = (\alpha/2)\boldsymbol\sigma\cdot(\bk+\bG)\psi_L$ current vertices, or `"large_block"` for $\psi_S = 0$ charge vertices; omitting `bispinor_lift` raises `ValueError`), returning spinor extent 4.
- `load` is **collective** and zero-pads the band axis to a multiple of the mesh size on that axis; `load_process_local` is **non-collective** on `jax.local_devices()[0]` with no band padding. `bands(...)` yields `((bc_lo, bc_hi), psi)` chunks from `load`.

```python
psi = wfn.load(bands=(0, nb), k=k_ids, sharding=band_spec,
               bispinor=use_bispinor, bispinor_lift="raw" if use_bispinor else None)
gvecs, ngk = wfn.gvecs(k=k_ids), wfn.ngk_valid(k=k_ids)
```

### KSpec {: #kspec }

| Value | Rows | Unfold |
|---|---|---|
| `"ibz"` | stored `WFN.h5` rows in file order | no |
| `"full_bz"` | all full-grid rows in `SymMaps.unfolded_kpts` order | yes |
| `Sequence[int]` | requested full-grid rows in given order | yes |
| `IBZRows(rows)` | requested stored `WFN.h5` rows (frozen dataclass, `rows: tuple[int, ...]`) | no |

### G tables {: #tables }

```python
loader.kvecs(*, k="full_bz") -> np.ndarray                  # (n_k, 3) crystal
loader.gvecs(*, k="full_bz", cache=True) -> np.ndarray      # (n_k, ngkmax, 3) int32
loader.ngk_valid(*, k="full_bz", cache=True) -> np.ndarray  # (n_k,) int32
loader.box_index(*, k="full_bz", cache=True) -> np.ndarray  # (n_k, ngkmax) int32
loader.box_index_dev(*, k="full_bz", mesh=None, sharding=None, cache=True) -> jax.Array
loader.get_gvec_nk(ik) -> np.ndarray                         # (ngk[ik], 3), stored row ik
```

`kvecs` and `gvecs` are matched row-for-row: always form $\bk + \bG$ from these two tables rather than rebuilding $\bk$ from `kgrid`. Pad entries past `ngk_valid` hold the FFT-box Nyquist-corner **pad sentinel** in `gvecs` (zero in $\psi$) and `n_rtot + g` in `box_index` so `mode='drop'` scatters skip them and `mode='fill'` gathers return zero. `box_index_dev` caches one replicated device buffer per `(k, mesh)`. Pass `cache=False` for one-off subsets.

### Streaming one star at a time {: #stars }

```python
loader.full_k_parent_groups(full_k=None) -> tuple[tuple[int, np.ndarray], ...]
loader.unfold_parent_to_full_k(parent_psi, *, parent, full_k, bispinor=False, bispinor_lift=None) -> jax.Array
loader.little_group_rows(parent) -> np.ndarray
loader.unfold_parent_by_row(parent_psi, *, parent, row) -> (child, gvecs)
loader.full_k_box_index_one_dev(full_k) -> jax.Array        # (1, ngkmax)
loader.ibz_box_index_one_dev(parent) -> jax.Array           # (1, ngkmax)
```

For memory-bounded full-BZ sweeps, load each parent once with `k=IBZRows((parent,))` and realize its children via `unfold_parent_to_full_k` without materializing full-grid G or phase tables.

### Symmetry, time reversal, occupations {: #symmetry }

| Member | Meaning |
|---|---|
| `symmetry()` | cached [`SymMaps`](symmetry_maps.md#symmaps) instance |
| `trs_holds`, `trs_reference` | measured two-component $\Theta$ bool and `DensitySymmetryReport` (alias `density_symmetry`) |
| `qe_symmetry_binding`, `qe_symmetry_diagnostic`, `resolve_qe_symmetry()`, `spinorbit` | authenticated QE schema receipt and `spinorbit` flag |
| `occupations_are_exact_integer`, `occupation_state_capacity`, `physical_density_band_stop` | integer-occupation check, $2/(n_{\rm spin} n_{\rm spinor})$, exclusive stop of nonzero occupations |
| `physical_density_occupations(*, k, unit_as_none=False)` | `(n_k, n_b)` float64 occupations; `k` must be **`'file'`** or **`'full_bz'`** only (not `KSpec` or `'ibz'`); returns `None` for exact insulators when `unit_as_none=True` |

### Lifecycle and module functions {: #lifecycle }

- `adopt_mesh(mesh)`: binds a mesh post-construction and re-evaluates `"auto"` backend selection (only upgrades `"eager"` auto loaders).
- `release_read_staging()` (collective): closes the `SlabIO` handle and frees host staging (~$\psi/P$ per rank). `WfnLoader.sync_read_staging()` drains posted native reads before direct h5py access.
- `close()`: releases collective and local file handles and propagates errors.

#### Module functions {: #functions }

`read_wfn_provenance(path) -> WfnProvenance` reads header metadata only (`path`, `energies`, `kpoints`, `nelec`, `nspinor`, `nbands`, `num_electrons`, `occupations_are_exact_integer`, `physical_density_band_stop`). `uniform_band_windows(b_lo, b_hi, width) -> list[tuple[int, np.ndarray]]` emits fixed-width `(lo, mask)` chunks (overlapping the last window with a 0/1 mask so FFT shapes stay constant). Underscored exports (`_phdf5_unfold_kernel`, `_get_bispinor_lift_jit`, `_bispinor_lift_kernel`) are internal test hooks.

## Backends {: #backends }

| Backend | Transport | Selected by `"auto"` when |
|---|---|---|
| `eager` | per-rank h5py read + host unfold | no mesh, single process, or `LORRAX_WFN_BACKEND=eager` |
| `phdf5` | collective MPI-IO read + device unfold | multi-process 2-D mesh with phdf5-enabled CUDA, ROCm, or host FFI library |

Both backends return byte-identical arrays. On a multi-process mesh without a phdf5 library, `"auto"` raises (instructing `LORRAX_WFN_BACKEND=eager`) instead of silently falling back. Rank 0 logs the selected backend once when `debug_print_enabled()` is active.

## Invariants and gotchas {: #gotchas }

- **Pair `gvecs` with `ngk_valid` and `kvecs`.** Pad slots hold the Nyquist sentinel in `gvecs` and zero in $\psi$; rebuilding $\bk$ from `kgrid` can shift reciprocal-lattice images.
- **Do not mix collective `load` and non-collective `load_process_local`.** Use `full_k_parent_groups` + `unfold_parent_to_full_k` for memory-bounded full-BZ sweeps.
- **Place replicated host tables with `lxkit.device_put_process_local`.** Calling `jax.device_put` on multi-process shardings triggers an all-gather.
- **Always close `WfnLoader` explicitly on multi-process meshes.** GC finalization cannot run collective MPI-IO closes.

## Where LORRAX uses it {: #used-by }

| File | Purpose |
|---|---|
| `src/common/psi_G_store.py`, `src/common/wfn_transforms.py` | sharded $\psi(\bG)$ store, FFT-box/centroid transforms, parent-star streaming |
| `src/gw/gw_jax.py`, `src/gw/kin_ion_io.py`, `src/psp/` | GW startup, kinetic/ionic/dipole/DFT matrix elements |
| `src/file_io/{qp_wfn,restart_bundle}.py`, `src/postprocess/rotate_wfn_to_qp.py` | `WFN_qp.h5` export, restart authentication |
| `src/file_io/parallel_transport.py` | neighboring-k overlaps for Berry curvature (QSGW velocity commutator $[\mathbf{A}_{\mathbf{k}}, \Sigma_{\mathbf{k}}]$) |
| `src/centroid/`, `src/bse/`, `src/tdagw/` | centroid selection, BSE and time-dependent drivers |
