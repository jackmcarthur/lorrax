# zeta_loader

`import zeta_loader` Reader for `tmp/zeta.h5`: ISDF interpolating vectors $\zeta_{\bq\mu}(\bG)$, per-$\bq$ G spheres, and headers, read collectively, locally, or header-only.
{: .page-summary }

`zeta_loader` reads `tmp/zeta.h5` (and legacy `zeta_q.h5` / bispinor siblings `zeta_q_mu{1,2,3}.h5`) produced by `gw.isdf_fitting` ([ISDF §1.1](../theory/isdf.md#isdf-ansatz), [files](../drivers/gw/files.md#zeta)): validating file completion and header/dataset agreement at open, serving collective sharded reads for $V_\bq$ and non-collective host reads for long-range channels, and providing a never-raising file probe. The separate ISDF interaction bundle (`tmp/interactions.h5` holding $V_\bq$ and $W_0$) is read via [`symmetry_maps`](symmetry_maps.md#qirr), not here.
{: .lead }

<div class="glance" markdown>

Import
:   `import zeta_loader` (`ZetaLoader` loads lazily via PEP 562; `probe_zeta_file` and `ZetaFileProbe` need only NumPy and `h5py`).

Depends on
:   `lxkit`, JAX, NumPy, `h5py`. At call time, `ZetaLoader` imports LORRAX host-tree modules `file_io.slab_io`, `file_io.mf_header`, `file_io.isdf_header`, `file_io.restart_bundle` (`read_isdf_header_from_file`), `file_io.commit_state` (`assert_committed`, `open_h5_settled`, `rank0_read_payload`), and `common.gvec_fft_box`. Direct-library callers run `runtime.source_closure.ensure_source_closure()` first (`ffi._services.ensure_on_path()` is a compatibility delegate).

Devices
:   Collective reads return `jax.Array` at `P(None, ('x', 'y'), None)`; header, probe, and local reads return host NumPy.

Used by
:   `gw.v_q_g_flat`, `gw.lr_channels`, `gw.gw_init`, `gw.epsmat_export`, `file_io.restart_bundle`, `bse.bsemat_export`, `tdagw.model` ([below](#used-by))

</div>

## File layout {: #file }

| Dataset | Shape, dtype | Meaning |
|---|---|---|
| `zeta_q_G` | `(n_q_on_disk, n_mu_disk, ngkmax)` `complex128` | $\zeta_{\bq\mu}(\bG)$ with per-$\bq$ FFT-box phase applied; zero for `g >= ngk[q]` |
| `isdf_header/gvec_components` | `(n_q, 3, ngkmax)` `int32` | Miller indices per slot; pad slots hold the FFT-box sentinel |
| `isdf_header/ngk`, `r_mu_fft_idx`, `zeta_is_done` | `(n_q,)`, `(N_mu, 3)`, `bool` | valid sphere counts, centroid indices, write-completion flag |
| `mf_header/` | — | copied from `WFN.h5` |

`n_q_on_disk` stores either the irreducible $\bq$ wedge (`SymMaps.q_irr_full_idx`) or the full grid. $\zeta$ is never unfolded on read: contract on the stored wedge and unfold bilinear operators with `symmetry_maps.unfold_isdf_operator`.

## ZetaLoader {: #zetaloader }

```python
ZetaLoader(path, *, mesh=None, mode="r", centroid_lattice=None)
```

| Argument | Meaning |
|---|---|
| `path` | `tmp/zeta.h5` (or legacy `zeta_q.h5` / bispinor sibling) |
| `mesh` | 2-D `('x', 'y')` mesh (`Px * Py == jax.process_count()`, or single-process emulated mesh); `None` opens **header-only** |
| `mode` | collective handle mode (default `"r"`) |
| `centroid_lattice` | expected centroid lattice in `file_io.isdf_header.off_box_lattice` form (`None` = FFT-box cells); mismatch raises `GATE isdf_centroid_lattice` |

With a mesh, rank 0 reads headers through `open_h5_settled` (Lustre settle retry), checks `assert_committed` (when `mode == "r"`), and broadcasts via `rank0_read_payload`; one collective `SlabIO` handle is kept open until `close()` (2–9× faster than reopening). Use as a context manager or call `close()` (idempotent). Construction raises `ValueError` if `zeta_is_done` is false, `n_mu_disk < n_rmu`, or header `ngkmax` disagrees with `zeta_q_G`.

### Header attributes {: #header }

Available at `mesh=None`: `nspin`, `nspinor`, `kgrid`, `fft_grid`, `bvec`, `blat`, `adot`, `cell_volume`, `kpoints`, `ifmax`, `sym_matrices`, `ntran`; ISDF metadata `n_rmu`, `r_mu_fft_idx`, `vertex_mu_L` (`0` charge, `1–3` current), `zeta_layout` (`'G_flat'` or legacy `'r_space'`), `gvec_components`, `ngk_per_q`, `ngkmax_zeta`, `zeta_cutoff_ry`, `zeta_is_done`; derived `n_q_on_disk`, `n_q_full`, `q_layout` (`'ibz'`/`'full_bz'`), `n_rmu_disk`, `n_G_sph_disk`, `n_rtot`.

### `gvecs`, `ngk_valid` {: #gvecs }

```python
loader.gvecs(*, q="ibz") -> np.ndarray       # (n_q, ngkmax, 3) int32
loader.ngk_valid(*, q="ibz") -> np.ndarray   # (n_q,) int32
```

`q` accepts `'ibz'`, `'full_bz'`, or a 1-D sequence of stored row indices. `gvecs()` transposes disk `(n_q, 3, ngkmax)` to `(n_q, ngkmax, 3)` and validates that pad slots match the `mf_header` FFT-box sentinel (matching [`WfnLoader.gvecs`](wfn_loader.md#tables)). Both raise on legacy `'r_space'` files.

### `read_zeta_G_slab` {: #slab }

```python
loader.read_zeta_G_slab(*, q_offset, q_count, mu_offset, mu_count, mesh=None) -> jax.Array
```

**Collective** production read returning `(q_count, mu_count, ngkmax)` `complex128` at `P(None, ('x', 'y'), None)`. `q_offset` indexes the stored $\bq$ axis. Extending `mu_count` past `n_rmu_disk` zero-pads automatically. Raises `RuntimeError` on header-only/closed loaders and `ValueError` on `'r_space'` files.

### `read_zeta_G_local` {: #local }

```python
loader.read_zeta_G_local(key) -> np.ndarray
```

**Non-collective** serial h5py read returning `zeta_q_G[key]` on the calling process (works at `mesh=None`; raises `RuntimeError` after `close()`). Production callers read only shard-local $\mu$ slices via `lxkit.device_put_process_tiles` (never `slice(None)` on large $N_\mu$):

```python
# inside device_put_process_tiles(shape, P(None, None, ('x', 'y')), tile):
block = zl.read_zeta_G_local((qi, slice(lo, hi), slots))
```

### `load` {: #load }

```python
loader.load(*, q="ibz", mu=None, sharding=None) -> jax.Array
```

Collective window matching `WfnLoader.load` (`mu`: half-open `(lo, hi)`, unit-step `slice`, or `None`; default sharding `P(None, ('x', 'y'), None)`). Validates request before transport: `'r_space'` → `ValueError`, `q='full_bz'` on a wedge file → `NotImplementedError`, strided `mu` → `ValueError`, missing mesh → `RuntimeError`. `loader.slab_io` exposes the raw `SlabIO` handle.

## `probe_zeta_file` {: #probe }

```python
probe_zeta_file(path) -> ZetaFileProbe
```

Pure NumPy + `h5py`, never raises for any input (missing, directory, truncated, foreign HDF5). `ZetaFileProbe` (`eq=False`) fields: `exists`, `readable`, `error`, `dataset_name` (`'zeta_q_G'`, `'zeta_q'`, or `None`), `mu_extent`, `zeta_done`, `r_mu_fft_idx`, `centroid_lattice` (`tuple | None`).

## Invariants and gotchas {: #gotchas }

- **Use `gvecs()`, not raw `gvec_components`.** Only `gvecs()` validates the FFT-box sentinel and transposes to `(n_q, ngkmax, 3)`; always mask with `ngk_valid`.
- **Keep `read_zeta_G_local` non-collective and shard-local.** Do not replace it with a collective read or read full `slice(None)` $\mu$ slabs in multi-rank paths.
- **Physical centroids are the first `n_rmu` rows.** On-disk `n_rmu_disk >= n_rmu` may be padded; wedge `q` indices map to the full grid via `SymMaps.q_irr_full_idx`.
- **$\bG = 0$ is column 0 of `zeta_q_G`.** Obtain full-grid $\bG = 0$ views via `symmetry_maps`, not a second dataset.

## Where LORRAX uses it {: #used-by }

| File | Purpose |
|---|---|
| `src/gw/v_q_g_flat.py` | bare $V_\bq$ from G-flat $\zeta$ (`read_zeta_G_slab` per $\bq$ tile) |
| `src/gw/lr_channels.py` | shard-local long-range $\zeta$ columns (`read_zeta_G_local` inside `device_put_process_tiles`) |
| `src/gw/gw_init.py`, `src/file_io/restart_bundle.py` | pre-fit guards (`probe_zeta_file`) and $\zeta$ reuse |
| `src/gw/epsmat_export.py`, `src/bse/bsemat_export.py`, `src/tdagw/model.py` | per-$\bq$ $\zeta$ for BGW exports and TD-GW |
