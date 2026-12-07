# zeta_loader

`services/zeta_loader/` is the reader and format-contract owner of `zeta_q.h5`
and its bispinor siblings `zeta_q_mu{1,2,3}.h5`: header surface, collective
slab/union reads feeding `V_q`, non-collective local reads, and a never-raising
zero-JAX file probe. It owns no ISDF fitting math (`isdf`, `gw.isdf_fitting`
own `zeta_rcond`, normal equations, and solver tiers).

`zeta_loader/__init__.py` uses PEP 562 lazy `__getattr__` so `import zeta_loader`
loads neither JAX nor LORRAX until `ZetaLoader` is accessed; `probe_zeta_file`
and `ZetaFileProbe` stay pure NumPy + h5py. In LORRAX, `from file_io import
ZetaLoader` lazily resolves to `file_io.restart_bundle.open_zeta`.

## Reuse this for…

| task | exact symbol | module | mesh sharding (`('x','y')`) | inputs → outputs |
|---|---|---|---|---|
| Production `V_q` G-flat ζ slab read | `ZetaLoader(path, mesh=mesh_xy).read_zeta_G_slab(...)` | `zeta_loader` | `P(None, ('x','y'), None)` | `(q_offset, q_count, mu_offset, mu_count)` → `(q_count, μ_pad, ngkmax)` c128 (zero-filled past disk μ) |
| Symbolic `q` / `μ` window read (contiguous or sparse `q`) | `ZetaLoader.load(*, q='ibz'\|seq, mu=None, sharding=None)` | `zeta_loader` | default `P(None, ('x','y'), None)` | contiguous → `read_slab`; sparse replicated-q → single union `read_slabs` + local gather |
| Non-collective rank-local tile / LR column read | `ZetaLoader.read_zeta_G_local(key)` | `zeta_loader` | host-local NumPy (no collective; works at `mesh=None`) | any h5py slice/key → `np.ndarray` |
| Validated per-q G sphere & valid lengths | `ZetaLoader.gvecs(q='ibz')`, `ZetaLoader.ngk_valid(q='ibz')` | `zeta_loader` | host NumPy int32 | `(q)` → `(n_q, ngkmax, 3)` sentinel-padded G, `(n_q,)` lengths |
| Pre-fit guard / standalone file probe (never raises) | `probe_zeta_file(path)` → `ZetaFileProbe` | `zeta_loader` | standalone (no JAX, no LORRAX) | `path` → `(exists, readable, error, dataset_name, mu_extent, zeta_done, r_mu_fft_idx, centroid_lattice)` |
| Producer-side ISDF normal equations & dense solve | `c_q_from_psi_sm`, `factor_c_q`, `solve_zeta_charge_dense`, `fit_galerkin_basis` | `isdf` | 2D face `P(None, 'x', 'y')` | centroid faces → `C_q`, Cholesky/factor, `ζ_q` |

## API

```python
import zeta_loader                                        # pure NumPy + h5py until ZetaLoader access

probe = zeta_loader.probe_zeta_file(path)                 # never raises
with zeta_loader.ZetaLoader(path, mesh=mesh_xy, centroid_lattice=None) as zl:
    zeta_G = zl.read_zeta_G_slab(q_offset=0, q_count=nq, mu_offset=0, mu_count=n_mu_pad)
    gvecs, ngk = zl.gvecs(q="ibz"), zl.ngk_valid(q="ibz")
```

After runtime startup (or `ffi._services.ensure_on_path()` for direct-library
callers), import top-level `zeta_loader` only; submodule imports fail
`tools/lint/test_layering.py`.

| method | contract |
|---|---|
| `ZetaLoader(path, *, mesh=None, mode='r', centroid_lattice=None)` | Opens header in one pass (`open_h5_settled`; when `mesh` is given, rank 0 reads once and broadcasts via `file_io.commit_state.rank0_read_payload` to prevent P-way Lustre MDS storms). `centroid_lattice` authenticates off-box refined lattices (`None` = FFT box; mismatch refuses with `GATE isdf_centroid_lattice`). |
| `read_zeta_G_slab(*, q_offset, q_count, mu_offset, mu_count, mesh=None)` | Collective `SlabIO.read_slab` of `(Q, μ, ngkmax)` c128 at `P(None, ('x','y'), None)`. Per-q FFT-box phase is already baked in; `mu_count` past disk extent zero-fills automatically. |
| `read_zeta_G_local(key)` | `zeta_q_G[key]` as host NumPy via a lazy serial `open_h5_settled` handle (closed by `close()`). Non-collective by contract; works at `mesh=None`. |
| `load(*, q='ibz'\|seq[int], mu=None, sharding=None)` | `q` (`'ibz'` or disk row indices) and `mu` (`(lo, hi)`, step-1 `slice`, or `None`); default sharding `P(None, ('x','y'), None)`. Non-contiguous `q` with replicated axis 0 issues ONE collective `SlabIO.read_slabs` union read + purely local squeeze/gather. Refuses `q='full_bz'` on IBZ files and strided `mu`. |
| `gvecs(*, q='ibz')`, `ngk_valid(*, q='ibz')` | Padded Miller indices (`(n_q, ngkmax, 3)` int32, FFT-box pad sentinel) and valid lengths. Revalidates stored `gvec_components` pad slots against `mf_header/fft_grid` and refuses on mismatch. |
| `probe_zeta_file(path) -> ZetaFileProbe` | One settled open (`_open_settled`, 5 s Lustre short-EOF retry), zero JAX/LORRAX. Never raises for any input (`None`, missing, directory, truncated); returns `ZetaFileProbe` including `centroid_lattice`. |
| `.slab_io`, `.close()`, context manager | Raw `SlabIO` escape hatch (refuses if `mesh=None` or closed); `close()` releases both collective and local handles. |

## Contract

- **One data layout:** every data method reads G-flat `zeta_q_G` and refuses
  r-space `zeta_q` by name. Layout dispatch `(('zeta_q_G', 1), ('zeta_q', 2))`
  lives once in `format.py`. Constructor still opens r-space files for
  header-only inspection.
- **`mesh=None` is header-only:** headers, `gvecs`, `ngk_valid`, `probe_zeta_file`,
  and `read_zeta_G_local` work without PHDF5 FFI; collective reads refuse naming
  the missing mesh. With a mesh, one `SlabIO` handle stays open for the loader's
  lifetime (staging > 32 MiB frees after H2D copy).
- **Checked unconditionally at open:**
  - `mode == 'r'` refuses `isdf_header/zeta_is_done = False` (no env override).
  - `n_rmu_disk >= n_rmu` for `zeta_q_G` (`==` for `zeta_q`).
  - `ngkmax_zeta == zeta_q_G.shape[2]` so collective and local plans never read
    different extents.
  - `centroid_lattice` matches the file's recorded lattice (`GATE isdf_centroid_lattice`).
- **Refusal order:** request/layout errors fire before stack/transport errors.
- **Byte identity:** collective and local plans return identical on-disk bytes.
- **G = 0 stored once:** `zeta_q_G[q, :, 0]` is G = (0, 0, 0) per stored parent
  q; derive full-BZ views via `symmetry_maps`, never a duplicate dataset.
- **Header surface (pinned by contract test):** `nspin`, `kgrid`, `fft_grid`,
  `sym_matrices`, `ntran`, `bvec`, `adot`, `blat`, `cell_volume`, `ifmax`,
  `kpoints`, `vertex_mu_L`, `r_mu_fft_idx`, `n_rmu`, `zeta_layout`,
  `gvec_components`, `ngk_per_q`, `ngkmax_zeta`, `zeta_cutoff_ry`,
  `zeta_is_done`, plus derived `n_q_on_disk`, `n_rtot_disk`, `n_rmu_disk`,
  `n_G_sph_disk`, `n_q_full`, `q_layout`, `n_rtot`.

## Backends

Collective reads use `SlabIO` over the PHDF5 FFI (CUDA, ROCm, or CPU legs,
`Px·Py == jax.process_count()`, plus emulated-CPU `_SerialBackend` for
single-process multi-device CPU tests); headers, probe, and local reads use
settled serial h5py. There is no backend switch or demotion. Host-tree seams
(`file_io.slab_io`, `file_io.mf_header`, `file_io.isdf_header`,
`file_io.restart_bundle`, `common.gvec_fft_box`) are call-time imports that
refuse by name outside a sealed LORRAX closure; `probe_zeta_file` works
standalone. Holding the handle open yields 2.3–9.4× CPU / 1.8–5.9× CUDA read
bandwidth over open-per-read (`services/zeta_loader/bench/baselines/`).

## Tests

`services/zeta_loader/tests/` (`-m zeta_loader` / `--only-service=zeta_loader`):
contract & header surface pins, AST guards (`test_zeta_loader_ast_guards.py`:
collective `SlabIO(mode='w')` creation before header copy, `ZETA_RCOND_DEFAULT`
constant), real multi-process checks (`test_zeta_loader_multiproc.py`: hostile
μ/q boundaries, ragged `ngk`, bispinor `n_rmu_C != n_rmu_T`, local vs
collective byte identity), import isolation, and skip honesty.

## Antipatterns

- **Opening `zeta_q.h5` with raw `h5py.File`** instead of `ZetaLoader` /
  `read_zeta_G_local`.
- **Making `read_zeta_G_local` collective** (turns rank-0 diagnostics into hangs).
- **Persisting a `g0_mu` mirror** or **writing padded extents to disk**.
- **Consuming `gvec_components` raw** instead of validated `gvecs()`.
- **Duplicating layout dispatch** outside `format.py` or hardcoding a
  `zeta_rcond` literal (import `gw.gw_config.ZETA_RCOND_DEFAULT`).
- **Reporting an emulated single-process mesh as a `P = 4` multi-process result.**
