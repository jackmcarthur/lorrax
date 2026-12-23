"""Host-resident ψ(G-flat) staging for reusable ψ(r)-chunk sources.

The one-time cache builder consumes ψ(G) one band chunk at a time, and the
ISDF fit later slices ψ(r) by band chunk and r chunk.  Holding ψ in full FFT-box
representation on host costs ``nb · ns · nx · ny · nz`` complex128 per
rank — for CrI3-class systems that's tens of GB.  Holding ψ in G-flat
representation instead costs ``nb · ns · ngkmax`` per rank, which is
~6-11% of the box for typical GW grids.

This rewrite (P4c) replaces the legacy g_box host-cache with a G-flat
staging pipeline:

* :class:`PsiGStore` stores per-rank tiles of shape
  ``(nk, nb_local, ns, ngkmax)`` instead of ``(nk, nb_local, ns, nx,
  ny, nz)``.
* :meth:`PsiGStore.read_local_band_chunk` returns one bc's per-rank
  band slab via ``io_callback``, padded to ``(nk, _bpd_max, ns,
  ngkmax)`` so the enclosing ``shard_map`` body sees a static return
  shape.

The store populates once and serves repeated r chunks through
:meth:`PsiGStore.iter_rchunk_bandwise`.  Its
host footprint is one band shard per process-addressable mesh cell; the
process total is the exact sum of those local tiles (one tile in the usual
one-rank-per-GPU launch).

The reader adapters (legacy h5py vs phdf5) collapse to a single
:class:`wfn_loader.WfnLoader` whose ``backend='auto'`` picks the
right path.
"""
from __future__ import annotations

import logging
from functools import lru_cache, partial
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import io_callback
from common.collectives import to_transpose_partner
from jax import shard_map
from common.wfn_layout import (band_sphere_spec, PSI_NMU_SPEC, PSI_MUNT_SPEC,
                               PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC)
from common.wfn_transforms import _priced_executable
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from runtime.padding import spec_divisor

_LOG = logging.getLogger("lorrax.psi_G_store")



def _zero_user_band_pad_in_shard(
    shard_data: np.ndarray,
    *,
    bc_range: tuple[int, int],
    shard_band_slice: slice,
    user_band_stop: int,
) -> np.ndarray:
    """Zero locally-owned padded bands inside one ψ(G-flat) shard.

    ``Meta.b_id_4`` may be larger than the user's requested ``nband`` so
    the band axis divides the device mesh.  The loader can still return
    real DFT coefficients for those padded slots when the WFN file has
    enough bands.  The centroid loader zeros them after extraction; this
    helper applies the same contract to the host ψ(G-flat) cache used
    by the r-chunk ζ fit.
    """
    b0, _ = (int(bc_range[0]), int(bc_range[1]))
    s0 = 0 if shard_band_slice.start is None else int(shard_band_slice.start)
    s1 = shard_data.shape[1] if shard_band_slice.stop is None else int(shard_band_slice.stop)
    step = 1 if shard_band_slice.step is None else int(shard_band_slice.step)
    if step != 1:
        raise ValueError(
            f"ψ(G-flat) shard band slice must be contiguous; got {shard_band_slice!r}")

    local_global_bands = b0 + np.arange(s0, s1, dtype=np.int64)
    pad_mask = local_global_bands >= int(user_band_stop)
    if not np.any(pad_mask):
        return shard_data

    out = np.array(shard_data, copy=True)
    out[:, pad_mask, :, :] = 0.0
    return out


def _mesh_device_coords(mesh: Mesh) -> dict:
    """Map only this process's addressable devices to global mesh cells."""
    global_coords = {
        id(dev): tuple(int(i) for i in idx)
        for idx, dev in np.ndenumerate(np.asarray(mesh.devices))
    }
    coords = {}
    for dev in mesh.local_devices:
        dev_id = id(dev)
        if dev_id not in global_coords:
            raise RuntimeError(
                "PsiGStore: a Mesh.local_devices entry is absent from "
                "Mesh.devices")
        coords[dev_id] = global_coords[dev_id]
    if not coords:
        raise RuntimeError(
            "PsiGStore: this process owns no addressable device in the mesh")
    return coords


def assert_band_chunks_divisible(band_chunk_ranges, world_size: int) -> None:
    """Refuse a band chunk whose width the per-rank tile would floor-divide.

    THE FLOOR DIVISION IS THE DEFECT SITE, so this is the refusal site.
    :class:`PsiGStore` splits each chunk's bands across all ``P`` ranks as
    ``(b_hi - b_lo) // P``; a width that is not a multiple of ``P`` loses
    ``width % P`` bands right there, in the store's own band accounting,
    and every consumer downstream then works on a store that is short
    those bands with the right shape, the right dtype and no other
    symptom.

    MEASURED (JID 57187694,
    ``reports/zeta_residue_2026-08-17/evidence/baseline_p4.log``): on the
    80 Ry scalar-Si deck the P=4 baseline's logical 50-band window split
    16+16+16+2; the last chunk gives ``bpd = 2 // 4 = 0`` and its two
    bands contributed nothing to ``z_q`` — at rc=0.

    ``gw.isdf_fitting`` fixed the PRODUCTION path on 2026-08-17 by padding
    the transport range up to a ``P`` multiple (``_bfe_transport``), and
    the r-tile Z_q build carried an equivalent consumer-side check.
    Neither made this one redundant: a guard living in ONE
    consumer is a guard the next consumer does not have, and the padding
    lives in ONE producer.  This function is on the object that performs
    the division, which is the only place every caller must pass through.

    ``ValueError`` and not ``assert``: the fix is an input change
    (``memory_per_device_gb`` sizes the band chunks), and an assert vanishes under ``python -O``,
    re-arming exactly the silent band-dropping it guards.
    """
    p = int(world_size)
    if p <= 0:
        raise ValueError(f"world_size must be positive, got {world_size!r}")
    from runtime.padding import authenticate_padded_axis
    for i, (b_lo, b_hi) in enumerate(band_chunk_ranges):
        authenticate_padded_axis(
            int(b_hi) - int(b_lo), int(b_hi) - int(b_lo), p,
            name=f"PsiGStore band chunk {i} [{int(b_lo)}, {int(b_hi)})")


class PsiGStore:
    """Host-resident ψ(G-flat) staging and reusable r-chunk source.

    Per locally-addressable mesh cell ``(x, y)`` owns one contiguous
    host tile of shape ``(nk, nb_local, ns, ngkmax)``.  The band axis
    inside each tile is ordered by band-chunk (bc) — block 0 holds
    bc 0's local bands, block 1 holds bc 1's local bands, and so on.
    For CrI3-scale, the new shape is ~14× smaller than the legacy
    g_box ``(nk, nb_local, ns, nx, ny, nz)`` shape.

    :meth:`read_local_band_chunk` is the public per-iter host-tile slicer used
    by the ``io_callback`` inside the cache builder's ``lax.scan`` body.
    It returns one bc's per-rank slab padded to
    ``(nk, _bpd_max, ns, ngkmax)`` so the scan body sees a static
    output shape every iteration.
    """

    def __init__(
        self,
        *,
        loader,
        mesh_xy: Mesh,
        band_chunk_ranges: tuple[tuple[int, int], ...],
        meta,
        bispinor: bool = False,
        bispinor_lift: str | None = None,
        band_pad_to: int | None = None,
        k_domain: str = "full_bz",
    ):
        self.loader = loader
        self.mesh = mesh_xy
        self.band_chunk_ranges = tuple(tuple(bc) for bc in band_chunk_ranges)
        self.meta = meta
        self.bispinor = bool(bispinor)
        self.bispinor_lift = bispinor_lift
        # Which k rows the store holds: the unfolded full BZ (the production
        # ζ-fit source) or the WFN file's own raw parent rows.  A parent-k
        # consumer wants the IBZ rows themselves, not their images, and the
        # loader's k table, box index and coefficient rows must all come from
        # the same domain or k and G fall out of gauge.
        self.k_domain = str(k_domain)
        if self.k_domain not in ("full_bz", "ibz"):
            raise ValueError(
                "PsiGStore: k_domain must be 'full_bz' or 'ibz'; got "
                f"{k_domain!r}")

        nk = (int(loader.nkpts) if self.k_domain == "ibz"
              else int(meta.nk_tot))
        ns = int(meta.nspinor)
        ngkmax = int(loader.ngkmax)
        p = spec_divisor(mesh_xy, band_sphere_spec(), axis=1)

        logical_widths = tuple(
            int(b_hi) - int(b_lo) for b_lo, b_hi in self.band_chunk_ranges)
        if band_pad_to is not None:
            band_pad_to = int(band_pad_to)
            if band_pad_to <= 0:
                raise ValueError(
                    f"PsiGStore: band_pad_to must be positive, got "
                    f"{band_pad_to}")
            too_wide = [
                (bc, width) for bc, width in zip(
                    self.band_chunk_ranges, logical_widths)
                if width > band_pad_to
            ]
            if too_wide:
                raise ValueError(
                    "PsiGStore: band_pad_to is smaller than a logical band "
                    f"chunk: band_pad_to={band_pad_to}, chunks={too_wide}")
            transport_ranges = tuple(
                (int(b_lo), int(b_lo) + band_pad_to)
                for b_lo, _ in self.band_chunk_ranges)
        else:
            transport_ranges = self.band_chunk_ranges
        self._band_pad_to = band_pad_to

        # Per-bc local band count: bands_per_device for ONE bc.  Used to
        # compute the per-rank tile's band-axis offsets (bc-stacked
        # ordering); the per-rank tile's full band axis is contiguous
        # across all bcs and lives at ``self._per_rank_shape[1]``.
        # ``band_pad_to`` is a transport carrier: a short logical final chunk
        # remains the range the caller sees, while ``load_psi_gflat_padded``
        # supplies exact-zero rows so the store can shard a uniform width.
        assert_band_chunks_divisible(transport_ranges, p)
        bpd_per_bc = [
            (int(b_hi) - int(b_lo)) // p
            for b_lo, b_hi in transport_ranges
        ]
        self._bpd_per_bc = tuple(bpd_per_bc)
        # Padded uniform per-bc local band count — used by
        # ``read_local_band_chunk`` so an ``io_callback`` inside a
        # ``lax.scan`` body sees a static return shape regardless of
        # which bc the traced index resolves to.  Round 6 Phase 2
        # restoration of the field originally added in commit
        # ``cdd0fba`` (deleted in ``5cadd4b`` when the flat-axis path
        # took over).  ``io_callback`` REQUIRES static ``out_sds`` at
        # trace time; ``_bpd_max`` is the closure-static value the
        # caller closes into ``ShapeDtypeStruct``.
        self._bpd_max = max(bpd_per_bc) if bpd_per_bc else 0
        offsets = [0]
        for bpd in bpd_per_bc:
            offsets.append(offsets[-1] + bpd)
        self._bc_band_offsets = tuple(offsets)
        self._nb_local = offsets[-1]
        self._per_rank_shape = (nk, self._nb_local, ns, ngkmax)

        self._dtype = jnp.complex128
        self._coords = _mesh_device_coords(mesh_xy)
        # host_tiles[(x, y)] = one contiguous numpy array of shape
        # _per_rank_shape, populated once below.
        self._host_tiles: dict = {}

        # Cache the box index (g_index) and Bloch-phase ingredients on
        # device once — they're shared across every cache-builder callback.
        self._g_index_dev: jax.Array | None = None
        self._kvecs_frac_dev: jax.Array | None = None
        self._sphere_tx = None
        if ngkmax > 0:
            try:
                from common.sphere_fft import SphereBoxPlan
                self._sphere_tx = SphereBoxPlan.from_box_index(
                    self.loader.box_index(k=self.k_domain),
                    tuple(int(s) for s in self.meta.fft_grid),
                )
            except (AttributeError, NotImplementedError, TypeError, ValueError):
                self._sphere_tx = None
        self._rchunk_kernel_cache: dict[int, object] = {}
        self._closed = False

        self._populate_from_loader()
        expected_host_bytes = (
            len(self._coords) * self._per_rank_shape_bytes())
        if self.host_cache_bytes != expected_host_bytes:
            raise RuntimeError(
                "PsiGStore: process-local host cache allocation drifted "
                f"from its exact bound: allocated={self.host_cache_bytes} "
                f"bytes, expected={expected_host_bytes} bytes for "
                f"{len(self._coords)} addressable mesh cells")
        if jax.process_index() == 0:
            host_gb = self.host_cache_bytes / 1e9
            _LOG.debug(f"  ψ(G-flat) host cache: {host_gb:.2f} GB/process resident")

    # ---------------------------------------------------------------------
    # Population — pulls from the WfnLoader, scatters into per-(x,y) tiles.
    # ---------------------------------------------------------------------
    def _populate_from_loader(self) -> None:
        """One ``loader.load(bands=bc)`` per band-chunk, then split the
        returned sharded jax.Array into per-(x, y) tiles on host.

        ``loader.load`` is a collective on the FFI backend or a
        broadcast-then-device-put on the eager backend; either way each
        rank's local shard of the (band-sharded) output is what we
        actually need to copy into the host tile.
        """
        # Allocate tiles on first population.
        for (x, y) in self._coords.values():
            if (x, y) not in self._host_tiles:
                self._host_tiles[(x, y)] = np.empty(
                    self._per_rank_shape, dtype=np.complex128)

        # NOTE: this read is deliberately SYNCHRONOUS.  A prefetching
        # async wfn reader (a worker thread issuing ``loader.load(bc+1)``
        # against bc[i]'s shard_to_host copy) was implemented, measured,
        # and deleted 2026-07-25: at MoS2 3×3 scale xprof shows
        # H2D/compute overlap_frac = 0.000 even with depth-2 prefetch —
        # XLA's stream scheduler does not pipeline our H2D against
        # compute.  If the async-reader story comes back at larger scale
        # (CrI3), rebuild it on ``common.async_io.AsyncDispatcher``, which
        # is still here and drives the SlabIO write side.
        from common import timing
        from common.wfn_transforms import load_psi_gflat_padded
        sharding_spec = band_sphere_spec()
        for bc_idx, bc_range in enumerate(self.band_chunk_ranges):
            bc_start, bc_end = int(bc_range[0]), int(bc_range[1])
            b_lo = self._bc_band_offsets[bc_idx]
            b_hi = self._bc_band_offsets[bc_idx + 1]
            # Past-mnband zero-pad — the cap-at-file-nbands + zero-pad +
            # reshard dance is single-sourced in
            # :func:`common.wfn_transforms.load_psi_gflat_padded` (same
            # contract as ``load_centroids_band_chunked``, commit
            # 2129fad).  ``None`` return = the entire bc range starts
            # at/past ``loader.nbands``: only band-pad rows the
            # ``_zero_user_band_pad_in_shard`` post-step would zero out
            # anyway, so skip the load entirely and zero-fill the tile span
            # directly.  This also covers a uniformly padded transport
            # carrier whose logical final chunk lies wholly beyond EOF.
            with timing.section("psi_G_store.populate.loader_load"):
                psi_G_bc = load_psi_gflat_padded(
                    self.loader, (bc_start, bc_end), mesh_xy=self.mesh,
                    bispinor=self.bispinor, k=self.k_domain,
                    pad_to=self._band_pad_to, sharding=sharding_spec,
                    bispinor_lift=self.bispinor_lift)
            if psi_G_bc is None:
                if b_hi - b_lo > 0:
                    for (x, y) in self._coords.values():
                        self._host_tiles[(x, y)][:, b_lo:b_hi, :, :] = 0
                continue
            with timing.section("psi_G_store.populate.shard_to_host"):
                for shard in psi_G_bc.addressable_shards:
                    x, y = self._coords[id(shard.device)]
                    tile = self._host_tiles[(x, y)]
                    shard_band_slice = shard.index[1]
                    data = _zero_user_band_pad_in_shard(
                        np.asarray(shard.data),
                        bc_range=bc_range,
                        shard_band_slice=shard_band_slice,
                        user_band_stop=int(getattr(self.meta, "b_id_4_user", self.meta.b_id_4)),
                    )
                    tile[:, b_lo:b_hi, :, :] = data
            del psi_G_bc  # release device memory before next bc

        # Stage box_index + kvecs once on device; reused across every
        # fetch.  These don't depend on the band range or r-chunk.
        if self._g_index_dev is None:
            # ``WfnLoader.box_index_dev`` deduplicates the device-resident
            # ``(nk, nx, ny, nz) int32`` g_index across every
            # ``psi_G_store`` instance that shares the same loader+mesh.
            # Without this dedupe, every ``fit_zeta_to_h5`` channel
            # (charge + 3 transverse on bispinor) device_put'd a fresh
            # REPLICATED buffer (0.16 GB/rank each), accumulating to
            # ~1.3 GB/rank wasted by V_q time (agent_h §3 Finding 3).
            self._g_index_dev = self.loader.box_index_dev(
                k=self.k_domain, mesh=self.mesh)
            # k and G are one gauge contract owned by WfnLoader. Rebuilding
            # k from integer grid labels can pick a different reciprocal-
            # lattice image than ``box_index``'s G table (notably on an
            # identity-only WFN whose stored full grid is centered).
            kvecs_frac = self.loader.kvecs(k=self.k_domain)
            # Process-local placement — see
            # ``common.collectives.device_put_process_local``: on a
            # multi-process mesh ``jax.device_put(numpy, sharding)``
            # fires JAX's hidden ``assert_equal`` all-gather.
            from common.collectives import device_put_process_local
            self._kvecs_frac_dev = device_put_process_local(
                kvecs_frac,
                NamedSharding(self.mesh, P(None, None)))

    def _clear_tiles(self) -> None:
        self._host_tiles.clear()

    def release_host_tiles(self) -> None:
        """Release coefficient tiles after their callbacks have drained.

        The device-resident box index and k vectors remain valid for cached
        r-space consumers.  :meth:`close` is the sole full teardown.
        """
        self._rchunk_kernel_cache.clear()
        self._clear_tiles()

    # ---------------------------------------------------------------------
    # Per-rank host-tile slice for one bc, padded to a static shape.
    # ---------------------------------------------------------------------
    # Round 6 Phase 2 restoration of the helper originally added in
    # commit ``cdd0fba`` and removed in ``5cadd4b`` when the (now-buggy)
    # flat-axis ``psi_G_device_full`` path took over.  The consumer is the
    # io_callback inside the r-chunk source kernels below.
    #
    # Static-shape contract: ``io_callback`` requires its ``out_sds`` to
    # be static at trace time, AND ``lax.scan`` requires the body output
    # shape to be uniform across iters.  ``_bpd_max = max(bpd_per_bc)``
    # is closure-static at ``__init__``; short-final-bc bands are
    # zero-padded to the same shape every iter.  The downstream L/R
    # band-mask zeros out pad rows so they contribute mathematically zero
    # to the pair-density einsum.
    #
    # NOTE the ``np.zeros`` (NOT ``np.empty``) on the pad-row buffer:
    # the math-neutrality of pad rows depends on them being EXACTLY
    # zero.  ``np.empty`` would leave garbage that the L/R mask might
    # zero-out at the einsum but could still pollute IFFT precision.

    @property
    def local_band_chunk_shape(self) -> tuple[int, int, int, int]:
        """Per-device host callback shape ``(nk, b_local, ns, ngkmax)``.

        This is the only shape a consumer needs in order to declare an
        ``io_callback`` result.  Keeping it public prevents r-chunk sources
        from reaching into ``_bpd_max`` or ``_per_rank_shape``.
        """
        nk, _, ns, ngkmax = self._per_rank_shape
        return (int(nk), int(self._bpd_max), int(ns), int(ngkmax))

    @property
    def host_cache_bytes(self) -> int:
        """Exact bytes in process-addressable coefficient host tiles."""
        return sum(int(tile.nbytes) for tile in self._host_tiles.values())

    @property
    def band_chunk_carrier(self) -> int:
        """Uniform global band width yielded for every logical chunk."""
        p = spec_divisor(self.mesh, band_sphere_spec(), axis=1)
        return int(self._bpd_max) * int(p)

    def read_local_band_chunk(self, x_idx, y_idx, bc_idx) -> np.ndarray:
        """Return one local band-chunk carrier from this process's host tile.

        Parameters
        ----------
        x_idx, y_idx
            ``jax.lax.axis_index('x') / ('y')`` int32 scalars (resolved
            to Python ints inside the io_callback host fn).
        bc_idx
            Traced int32 scalar in ``[0, len(band_chunk_ranges))``.

        Returns
        -------
        np.ndarray
            Shape ``(nk, _bpd_max, ns, ngkmax)`` c128.  The first
            ``self._bpd_per_bc[bc]`` band rows hold the real bc data;
            the remaining ``_bpd_max - bpd_per_bc[bc]`` rows are zero
            (math-neutral when consumed under a band mask).

        Lifetime contract: host tiles must remain valid for the full
        duration of the enclosing kernel jit because ``io_callback`` fires
        asynchronously inside the kernel.
        """
        if getattr(self, "_closed", False):
            raise RuntimeError(
                "PsiGStore.read_local_band_chunk: the store is closed")
        if not self._host_tiles:
            raise RuntimeError(
                "PsiGStore.read_local_band_chunk: host tiles were released")
        x, y, bc = int(x_idx), int(y_idx), int(bc_idx)
        if not 0 <= bc < len(self.band_chunk_ranges):
            raise ValueError(
                f"read_local_band_chunk: bc_idx={bc} not in "
                f"[0, {len(self.band_chunk_ranges)})")
        tile = self._host_tiles[(x, y)]
        b_lo = self._bc_band_offsets[bc]
        b_hi = self._bc_band_offsets[bc + 1]
        nk, _, ns, ngkmax = tile.shape
        out = np.zeros((nk, self._bpd_max, ns, ngkmax), dtype=tile.dtype)
        out[:, : b_hi - b_lo, :, :] = tile[:, b_lo:b_hi, :, :]
        return out

    def _stage_band_chunk_direct(self, bc_idx: int):
        """Stage band chunk ``bc_idx`` onto local devices via direct H2D (zero ``io_callback``)."""
        from common.collectives import put_local_device_shards

        nk, _bpd, ns, ngkmax = self.local_band_chunk_shape
        global_shape = (nk, int(self.band_chunk_carrier), ns, ngkmax)
        sharding = NamedSharding(self.mesh, band_sphere_spec())
        coords = _mesh_device_coords(self.mesh)
        local_pairs = [
            (dev, self.read_local_band_chunk(coords[id(dev)][0], coords[id(dev)][1], bc_idx))
            for dev in self.mesh.local_devices
        ]
        return put_local_device_shards(global_shape, sharding, local_pairs)

    def _rchunk_kernel_direct(self, n_r_carrier: int):
        """One cached direct-H2D → band-sharded r-carrier executable (zero ``io_callback``)."""
        key = ("direct_rchunk", int(n_r_carrier))
        fn = self._rchunk_kernel_cache.get(key)
        if fn is not None:
            return fn

        from common.wfn_transforms import to_rchunk_inner

        fft_grid = tuple(int(s) for s in self.meta.fft_grid)
        sphere_tx = self._sphere_tx
        mesh = self.mesh
        n_r_i = int(n_r_carrier)

        @partial(
            shard_map,
            mesh=self.mesh,
            in_specs=(band_sphere_spec(), P(None, None), P(None, None), P()),
            out_specs=band_sphere_spec(),
            check_vma=False,
        )
        def _local(psi_G_bc, g_index_dev, kvecs_frac_dev, r_start):
            return to_rchunk_inner(
                psi_G_bc, g_index_dev, fft_grid,
                r_start, n_r_i, norm="ortho",
                kvecs_frac=kvecs_frac_dev,
                sphere_tx=sphere_tx, mesh=mesh)

        rep = NamedSharding(self.mesh, P())
        layout = NamedSharding(self.mesh, band_sphere_spec())
        fn = jax.jit(
            _local,
            in_shardings=(
                layout,
                NamedSharding(self.mesh, P(None, None)),
                NamedSharding(self.mesh, P(None, None)), rep),
            out_shardings=layout,
        )
        self._rchunk_kernel_cache[key] = fn
        return fn

    def _rchunk_kernel(self, n_r_carrier: int):
        """One cached host-store → band-sharded r-carrier executable."""
        from runtime.jax_support import has_local_cpu_device
        if not has_local_cpu_device():
            raise RuntimeError(
                "GATE psi_g_store_io_callback: _rchunk_kernel requires a local CPU device "
                "for io_callback; use iter_rchunk_bandwise() or include 'cpu' in JAX_PLATFORMS."
            )
        n_r_carrier = int(n_r_carrier)
        fn = self._rchunk_kernel_cache.get(n_r_carrier)
        if fn is not None:
            return fn

        from common.wfn_transforms import to_rchunk_inner

        store = self
        fft_grid = tuple(int(s) for s in self.meta.fft_grid)
        sphere_tx = self._sphere_tx
        mesh = self.mesh
        out_sds = jax.ShapeDtypeStruct(
            self.local_band_chunk_shape, jnp.complex128)

        def _read_host(x_idx, y_idx, bc_idx):
            return store.read_local_band_chunk(x_idx, y_idx, bc_idx)

        @partial(
            shard_map,
            mesh=self.mesh,
            in_specs=(P(None, None), P(None, None), P(), P()),
            out_specs=band_sphere_spec(),
            check_vma=False,
        )
        def _local(g_index_dev, kvecs_frac_dev, r_start, bc_idx):
            x_idx = jax.lax.axis_index('x')
            y_idx = jax.lax.axis_index('y')
            psi_G_bc = io_callback(
                _read_host, out_sds, x_idx, y_idx, bc_idx, ordered=False)
            return to_rchunk_inner(
                psi_G_bc, g_index_dev, fft_grid,
                r_start, n_r_carrier, norm="ortho",
                kvecs_frac=kvecs_frac_dev,
                sphere_tx=sphere_tx, mesh=mesh)

        def _call(g_index_dev, kvecs_frac_dev, r_start, bc_idx):
            return _local(g_index_dev, kvecs_frac_dev, r_start, bc_idx)

        rep = NamedSharding(self.mesh, P())
        _run = jax.jit(
            _call,
            in_shardings=(
                NamedSharding(self.mesh, P(None, None)),
                NamedSharding(self.mesh, P(None, None)), rep, rep),
            out_shardings=NamedSharding(self.mesh, band_sphere_spec()),
        )
        self._rchunk_kernel_cache[n_r_carrier] = _run
        return _run

    def iter_rchunk_bandwise(
        self,
        r_start: int,
        r_end: int,
        *,
        product_r_spec: P,
    ):
        """Yield cached-WFN ``(band_range, ψ_band(r_chunk))`` pairs.

        Coefficients were read exactly once when this store was constructed.
        Each iteration pulls the process-local G-flat tile through
        ``io_callback``, calls the canonical ``to_rchunk_inner`` FFT/Bloch
        transform, then takes the canonical staged product-band → product-r
        exchange.  No WFN reader or symmetry/FFT formula lives here.

        ``product_r_spec`` is explicit so a consumer's Q layout cannot drift
        from its source.  The one supported contract is
        ``P(None,None,None,('y','x'))``.  Only a terminal logical slab may be
        padded; its carrier tail is exact zero.

        The caller must finish consuming returned arrays before ``close()``;
        an ``io_callback`` may still be in flight while a JAX array is pending.
        """
        if self._closed:
            raise RuntimeError("PsiGStore.iter_rchunk_bandwise: store is closed")
        if not self._host_tiles:
            raise RuntimeError(
                "PsiGStore.iter_rchunk_bandwise: host tiles were released")
        from common.wfn_transforms import prepare_rchunk_carrier
        r_start = int(r_start)
        r_end = int(r_end)
        r_axis, _, finish_r_carrier = prepare_rchunk_carrier(
            self.mesh,
            r_start=r_start,
            r_end=r_end,
            n_rtot=self.meta.n_rtot,
            product_r_spec=product_r_spec,
        )
        from common.collectives import device_put_process_local_cached
        from runtime.jax_support import jit_debug_callback_safe
        rep = NamedSharding(self.mesh, P())
        r_start_dev = device_put_process_local_cached(np.int32(r_start), rep)
        use_io_cb = jit_debug_callback_safe()
        kernel = self._rchunk_kernel(r_axis.carrier) if use_io_cb else self._rchunk_kernel_direct(r_axis.carrier)
        for bc_idx, bc_range in enumerate(self.band_chunk_ranges):
            if use_io_cb:
                psi_band_r = kernel(
                    self.g_index, self.kvecs_frac, r_start_dev,
                    device_put_process_local_cached(np.int32(bc_idx), rep))
            else:
                psi_G_bc = self._stage_band_chunk_direct(bc_idx)
                psi_band_r = None
                try:
                    psi_band_r = kernel(
                        psi_G_bc, self.g_index, self.kvecs_frac, r_start_dev)
                finally:
                    if psi_band_r is not psi_G_bc and not psi_G_bc.is_deleted():
                        psi_G_bc.delete()
            psi_product_r = finish_r_carrier(psi_band_r)
            yield tuple(int(v) for v in bc_range), psi_product_r

    # ---------------------------------------------------------------------
    # Transform-once sources.  ``iter_rchunk_bandwise`` above repeats the
    # full-box IFFT for every r chunk; the sources below transform each
    # G-flat row ONCE over the whole grid (the same ``to_rchunk_inner`` at
    # ``r0 = 0``, ``r_len = n_rtot``), hold that band-sharded ψ(r) slab, and
    # then cut it into the caller's r chunks through the same canonical
    # ``prepare_rchunk_carrier`` exchange.  A consumer therefore pays one
    # IFFT and one band->r all-to-all per row per pass.
    # ---------------------------------------------------------------------
    def _band_owner_map(self):
        """``{device: (flat band-block owner, flat row-block index)}`` for
        the band-sphere layout, from JAX's own sharding index maps."""
        p = spec_divisor(self.mesh, band_sphere_spec(), axis=1)
        nk, _, ns, ngkmax = self._per_rank_shape
        band_map = NamedSharding(self.mesh, band_sphere_spec()) \
            .devices_indices_map((1, p, 1, 1))
        row_map = NamedSharding(self.mesh, P(("x", "y"), None, None)) \
            .devices_indices_map((p, 1, 1))
        return {dev: (int(band_map[dev][1].start or 0),
                      int(row_map[dev][0].start or 0))
                for dev in band_map}

    def state_row_owners(self, states, *, band_start: int, band_count: int):
        """Host tile address of stacked states ``s = k*band_count + b``.

        Returns ``(owner, k, tile_band)``: the flat band-block owner of each
        state (the device whose host tile holds it) and its row in that tile.
        """
        states = np.asarray(states, dtype=np.int64).reshape(-1)
        nk = int(self._per_rank_shape[0])
        band_start, band_count = int(band_start), int(band_count)
        k_idx = states // band_count
        band = band_start + states % band_count
        lo = np.asarray([int(b0) for b0, _ in self.band_chunk_ranges])
        hi = np.asarray([int(b1) for _, b1 in self.band_chunk_ranges])
        bc = np.searchsorted(hi, band, side="right")
        if (np.any(states < 0) or np.any(k_idx >= nk)
                or np.any(bc >= len(lo)) or np.any(band < lo[np.minimum(
                    bc, len(lo) - 1)])):
            raise ValueError(
                "state_row_owners: a requested state lies outside the "
                f"store's k extent {nk} or bands {self.band_chunk_ranges}")
        bpd = np.asarray(self._bpd_per_bc, dtype=np.int64)[bc]
        within = band - lo[bc]
        return (within // bpd, k_idx,
                np.asarray(self._bc_band_offsets)[bc] + within % bpd)

    def gather_state_rows(self, states, *, band_start: int, band_count: int,
                          row_multiple: int = 1):
        """Stage selected stacked states ``s = k*band_count + b`` on device.

        Each device takes the requested rows that its own host tile already
        holds, so this is a host copy plus one H2D placement with no
        collective.  Returns ``(rows, row_k, row_state)``: ``rows`` has shape
        ``(P*n_loc, ns, ngkmax)`` on ``P(('x','y'),None,None)`` (exact-zero
        pad rows), ``row_k`` the ``(P*n_loc,)`` int32 k index of every row
        slot on ``P(('x','y'))``, and ``row_state`` the host ``(P*n_loc,)``
        stacked-state label of every slot (``-1`` = pad), identical on every
        process.  ``n_loc`` is the largest per-device count, padded through
        ``runtime.padding`` to a multiple of ``row_multiple``.
        """
        if self._closed or not self._host_tiles:
            raise RuntimeError("PsiGStore.gather_state_rows: store is closed")
        from runtime.padding import padded_axis
        states = np.asarray(states, dtype=np.int64).reshape(-1)
        _, _, ns, ngkmax = self._per_rank_shape
        band_count = int(band_count)
        owner, k_idx, tile_band = self.state_row_owners(
            states, band_start=band_start, band_count=band_count)

        owners = self._band_owner_map()
        counts = {o: int(np.count_nonzero(owner == o))
                  for o, _ in owners.values()}
        n_loc = padded_axis(
            max(1, max(counts.values())), int(row_multiple),
            name="PsiGStore gathered-row carrier").carrier
        p = len(owners)
        row_state = np.full(p * n_loc, -1, dtype=np.int64)
        for o, q in owners.values():
            pick = np.flatnonzero(owner == o)
            row_state[q * n_loc:q * n_loc + pick.size] = states[pick]
        row_k = np.where(row_state >= 0, row_state // band_count, 0)

        # Each device's block is copied out of its OWN host tile and placed on
        # that device only: the collectives service's zero-collective
        # per-device restore, never a replicated or gathered payload.
        from common.collectives import (
            HostSpill, _ordered_local_devices, device_put_process_local, restore_from_host)
        row_sharding = NamedSharding(self.mesh, P(("x", "y"), None, None))
        shards = []
        for dev in _ordered_local_devices(row_sharding, list(self.mesh.local_devices)):
            o, _ = owners[dev]
            pick = np.flatnonzero(owner == o)
            block = np.zeros((n_loc, ns, ngkmax), dtype=np.complex128)
            tile = self._host_tiles[self._coords[id(dev)]]
            block[:pick.size] = tile[k_idx[pick], tile_band[pick]]
            shards.append((dev, block))
        rows = restore_from_host(HostSpill(
            shape=(p * n_loc, ns, ngkmax), sharding=row_sharding,
            shards=shards))
        row_k_dev = device_put_process_local(
            row_k.astype(np.int32), NamedSharding(self.mesh, P(("x", "y"))))
        return rows, row_k_dev, row_state

    def _rows_fullr_kernel(self, n_rows: int, fft_rows: int):
        """Rows ψ(G) → band-sharded full-grid ψ(r), ``fft_rows`` at a time."""
        key = ("rows", int(n_rows), int(fft_rows))
        fn = self._rchunk_kernel_cache.get(key)
        if fn is not None:
            return fn
        from common.wfn_transforms import to_rchunk_inner
        p = spec_divisor(self.mesh, band_sphere_spec(), axis=1)
        n_loc, t = int(n_rows) // p, int(fft_rows)
        if n_loc * p != int(n_rows) or t <= 0 or n_loc % t:
            raise ValueError(
                f"_rows_fullr_kernel: {n_rows} rows over {p} devices must "
                f"split into whole {fft_rows}-row transform tiles")
        fft_grid = tuple(int(s) for s in self.meta.fft_grid)
        n_rtot = int(self.meta.n_rtot)
        sphere_tx = self._sphere_tx
        mesh = self.mesh
        _, _, ns, ngkmax = self._per_rank_shape

        @partial(
            shard_map, mesh=self.mesh,
            in_specs=(P(("x", "y"), None, None), P(("x", "y")),
                      P(None, None), P(None, None)),
            out_specs=band_sphere_spec(), check_vma=False)
        def _local(rows, row_k, g_index, kvecs_frac):
            def _tile(args):
                psi_t, k_t = args
                return to_rchunk_inner(
                    psi_t[:, None], g_index[k_t], fft_grid, 0, n_rtot,
                    norm="ortho", kvecs_frac=kvecs_frac[k_t],
                    sphere_tx=sphere_tx, mesh=mesh)[:, 0]
            out = jax.lax.map(_tile, (rows.reshape(n_loc // t, t, ns, ngkmax),
                                      row_k.reshape(n_loc // t, t)))
            return out.reshape(1, n_loc, ns, n_rtot)

        fn = jax.jit(
            _local,
            in_shardings=(
                NamedSharding(self.mesh, P(("x", "y"), None, None)),
                NamedSharding(self.mesh, P(("x", "y"))),
                NamedSharding(self.mesh, P(None, None)),
                NamedSharding(self.mesh, P(None, None))),
            out_shardings=NamedSharding(self.mesh, band_sphere_spec()))
        self._rchunk_kernel_cache[key] = fn
        return fn

    def _bandchunk_fullr_kernel_direct(self, k_tile: int):
        """One cached direct-H2D → band-sharded full-grid ψ(r) (zero ``io_callback``)."""
        kt = int(k_tile)
        key = ("direct_bandchunk", kt)
        fn = self._rchunk_kernel_cache.get(key)
        if fn is not None:
            return fn
        from common.wfn_transforms import to_rchunk_inner
        nk, bpd, ns, _ngkmax = self.local_band_chunk_shape
        if kt <= 0 or nk % kt:
            raise ValueError(
                f"_bandchunk_fullr_kernel_direct: k_tile={kt} must divide nk={nk}")
        fft_grid = tuple(int(s) for s in self.meta.fft_grid)
        n_rtot = int(self.meta.n_rtot)
        sphere_tx = self._sphere_tx
        mesh = self.mesh

        @partial(
            shard_map, mesh=self.mesh,
            in_specs=(band_sphere_spec(), P(None, None), P(None, None)),
            out_specs=band_sphere_spec(), check_vma=False)
        def _local(psi_G, g_index, kvecs_frac):
            def _tile(args):
                psi_t, g_t, kv_t = args
                return to_rchunk_inner(
                    psi_t, g_t, fft_grid, 0, n_rtot, norm="ortho",
                    kvecs_frac=kv_t, sphere_tx=sphere_tx, mesh=mesh)
            split = lambda a: a.reshape(nk // kt, kt, *a.shape[1:])
            out = jax.lax.map(
                _tile, (split(psi_G), split(g_index), split(kvecs_frac)))
            return out.reshape(nk, bpd, ns, n_rtot)

        layout = NamedSharding(self.mesh, band_sphere_spec())
        fn = jax.jit(
            _local,
            in_shardings=(
                layout,
                NamedSharding(self.mesh, P(None, None)),
                NamedSharding(self.mesh, P(None, None))),
            out_shardings=layout)
        self._rchunk_kernel_cache[key] = fn
        return fn

    def _bandchunk_fullr_kernel(self, k_tile: int):
        """One band chunk's host tile → band-sharded full-grid ψ(r).

        ``k_tile`` k rows share one FFT box; it must divide ``nk``.
        """
        from runtime.jax_support import has_local_cpu_device
        if not has_local_cpu_device():
            raise RuntimeError(
                "GATE psi_g_store_io_callback: _bandchunk_fullr_kernel requires a local CPU "
                "device for io_callback; use iter_bandchunks_rchunks() or include 'cpu' in JAX_PLATFORMS."
            )
        key = ("bandchunk", int(k_tile))
        fn = self._rchunk_kernel_cache.get(key)
        if fn is not None:
            return fn
        from common.wfn_transforms import to_rchunk_inner
        store = self
        nk, bpd, ns, ngkmax = self.local_band_chunk_shape
        kt = int(k_tile)
        if kt <= 0 or nk % kt:
            raise ValueError(
                f"_bandchunk_fullr_kernel: k_tile={kt} must divide nk={nk}")
        fft_grid = tuple(int(s) for s in self.meta.fft_grid)
        n_rtot = int(self.meta.n_rtot)
        sphere_tx = self._sphere_tx
        mesh = self.mesh
        out_sds = jax.ShapeDtypeStruct((nk, bpd, ns, ngkmax), jnp.complex128)

        def _read_host(x_idx, y_idx, bc_idx):
            return store.read_local_band_chunk(x_idx, y_idx, bc_idx)

        @partial(
            shard_map, mesh=self.mesh,
            in_specs=(P(None, None), P(None, None), P()),
            out_specs=band_sphere_spec(), check_vma=False)
        def _local(g_index, kvecs_frac, bc_idx):
            psi_G = io_callback(
                _read_host, out_sds, jax.lax.axis_index('x'),
                jax.lax.axis_index('y'), bc_idx, ordered=False)

            def _tile(args):
                psi_t, g_t, kv_t = args
                return to_rchunk_inner(
                    psi_t, g_t, fft_grid, 0, n_rtot, norm="ortho",
                    kvecs_frac=kv_t, sphere_tx=sphere_tx, mesh=mesh)
            split = lambda a: a.reshape(nk // kt, kt, *a.shape[1:])
            out = jax.lax.map(
                _tile, (split(psi_G), split(g_index), split(kvecs_frac)))
            return out.reshape(nk, bpd, ns, n_rtot)

        rep = NamedSharding(self.mesh, P())
        fn = jax.jit(
            _local,
            in_shardings=(
                NamedSharding(self.mesh, P(None, None)),
                NamedSharding(self.mesh, P(None, None)), rep),
            out_shardings=NamedSharding(self.mesh, band_sphere_spec()))
        self._rchunk_kernel_cache[key] = fn
        return fn

    def _slice_rchunk_kernel(self, r_carrier: int):
        """Band-sharded full-grid slab → one padded r-chunk carrier (local)."""
        key = ("slice", int(r_carrier))
        fn = self._rchunk_kernel_cache.get(key)
        if fn is not None:
            return fn
        from common.wfn_transforms import take_rchunk_padded
        layout = NamedSharding(self.mesh, band_sphere_spec())

        @partial(
            shard_map, mesh=self.mesh,
            in_specs=(band_sphere_spec(), P()), out_specs=band_sphere_spec(),
            check_vma=False)
        def _local(full, r0):
            return take_rchunk_padded(full, r0, int(r_carrier))

        fn = jax.jit(_local, in_shardings=(layout, NamedSharding(
            self.mesh, P())), out_shardings=layout)
        self._rchunk_kernel_cache[key] = fn
        return fn

    def _iter_fullr_rchunks(self, psi_full, r_chunk_ranges, product_r_spec):
        from common.collectives import device_put_process_local_cached
        from common.wfn_transforms import prepare_rchunk_carrier
        rep = NamedSharding(self.mesh, P())
        for r_idx, (r0, r1) in enumerate(r_chunk_ranges):
            key = ("carrier", int(r0), int(r1), tuple(product_r_spec))
            if key not in self._rchunk_kernel_cache:
                self._rchunk_kernel_cache[key] = prepare_rchunk_carrier(
                    self.mesh, r_start=int(r0), r_end=int(r1),
                    n_rtot=self.meta.n_rtot, product_r_spec=product_r_spec)
            r_axis, _, finish = self._rchunk_kernel_cache[key]
            slab = self._slice_rchunk_kernel(r_axis.carrier)(
                psi_full, device_put_process_local_cached(np.int32(r0), rep))
            last = finish(slab)
            del slab
            yield r_idx, last
        # Every reader of ``psi_full`` has run once its last chunk exists, so
        # the caller's next full-grid slab cannot coexist with this one.
        jax.block_until_ready(last)

    def iter_rows_rchunks(self, rows, row_k, r_chunk_ranges, *,
                          product_r_spec: P, fft_rows: int):
        """Yield ``(r_idx, ψ_rows(r_chunk))`` from rows transformed once.

        ``rows``/``row_k`` come from :meth:`gather_state_rows`.  Every yielded
        slab has shape ``(1, P*n_loc, ns, r_carrier)`` on ``product_r_spec``
        (rows in the gathered slot order, r over the full mesh product).
        """
        if self._closed:
            raise RuntimeError("PsiGStore.iter_rows_rchunks: store is closed")
        kernel = self._rows_fullr_kernel(int(rows.shape[0]), int(fft_rows))
        psi_full = kernel(rows, row_k, self.g_index, self.kvecs_frac)
        yield from self._iter_fullr_rchunks(
            psi_full, r_chunk_ranges, product_r_spec)

    def iter_bandchunks_rchunks(self, r_chunk_ranges, *,
                                product_r_spec: P, k_tile: int):
        """Yield ``(band_range, r_idx, ψ_band(r_chunk))``, one IFFT per state.

        The loop-inverted twin of :meth:`iter_rchunk_bandwise`: band chunks
        outside, r chunks inside, and each band chunk transformed once over
        the whole grid.  Slabs have the same shape and layout as that
        iterator's.
        """
        if self._closed or not self._host_tiles:
            raise RuntimeError(
                "PsiGStore.iter_bandchunks_rchunks: store is closed")
        from common.collectives import device_put_process_local_cached
        from runtime.jax_support import jit_debug_callback_safe
        rep = NamedSharding(self.mesh, P())
        use_io_cb = jit_debug_callback_safe()
        kernel = self._bandchunk_fullr_kernel(int(k_tile)) if use_io_cb else self._bandchunk_fullr_kernel_direct(int(k_tile))
        for bc_idx, bc_range in enumerate(self.band_chunk_ranges):
            if use_io_cb:
                psi_full = kernel(self.g_index, self.kvecs_frac,
                                  device_put_process_local_cached(np.int32(bc_idx), rep))
            else:
                psi_G_bc = self._stage_band_chunk_direct(bc_idx)
                psi_full = None
                try:
                    psi_full = kernel(psi_G_bc, self.g_index, self.kvecs_frac)
                finally:
                    if psi_full is not psi_G_bc and not psi_G_bc.is_deleted():
                        psi_G_bc.delete()
            for r_idx, slab in self._iter_fullr_rchunks(
                    psi_full, r_chunk_ranges, product_r_spec):
                yield tuple(int(v) for v in bc_range), r_idx, slab
            del psi_full

    @property
    def g_index(self) -> jax.Array:
        """Replicated ``(nk_tot, ngkmax)`` int32 per-k sphere index.

        Staged on device by ``_populate_from_loader``.  Used by
        ``gflat_to_rchunk``.
        """
        if self._g_index_dev is None:
            raise RuntimeError(
                "g_index: store population did not stage the box index")
        return self._g_index_dev

    @property
    def kvecs_frac(self) -> jax.Array:
        """Replicated ``(nk_tot, 3)`` float64 fractional k-vectors."""
        if self._kvecs_frac_dev is None:
            raise RuntimeError(
                "kvecs_frac: store population did not stage k vectors")
        return self._kvecs_frac_dev

    def close(self) -> None:
        """Release all store resources; the shared loader remains caller-owned."""
        if hasattr(jax, "effects_barrier"):
            jax.effects_barrier()
        self.release_host_tiles()
        self._g_index_dev = None
        self._kvecs_frac_dev = None
        self._closed = True

    def __enter__(self) -> "PsiGStore":
        if self._closed:
            raise RuntimeError("PsiGStore.__enter__: store is closed")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _per_rank_shape_bytes(self) -> int:
        return int(np.prod(self._per_rank_shape)) * 16  # complex128


def build_psi_G_store(
    *,
    wfn,
    mesh_xy: Mesh,
    meta,
    band_chunk_ranges,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    band_pad_to: int | None = None,
    k_domain: str = "full_bz",
) -> PsiGStore:
    """Construct the one ψ(G-flat) host store.

    Single backend choice: :class:`wfn_loader.WfnLoader`.
    ``backend='auto'`` picks the FFI phdf5 path when multi-rank GPU +
    mesh + .so present; falls back to eager h5py otherwise.  CPU and
    single-process tests get the eager path automatically.

    ``band_pad_to`` supplies a uniform, exactly-zero-padded transport width
    while preserving the logical ``band_chunk_ranges`` exposed by the store.
    It must be at least every logical chunk width and divisible by the
    band-sharding mesh product.

    ``k_domain='ibz'`` builds the store over the WFN file's own raw parent
    rows (``loader.nkpts`` of them) instead of the unfolded full BZ, for a
    consumer that works at parent k.
    """
    loader = wfn  # reuse top-level WfnLoader; opening a second one would
                  # re-slurp wfns/coeffs into host RAM.
    return PsiGStore(
        loader=loader, mesh_xy=mesh_xy,
        band_chunk_ranges=band_chunk_ranges, meta=meta,
        bispinor=bispinor, bispinor_lift=bispinor_lift,
        band_pad_to=band_pad_to, k_domain=k_domain)


# ===========================================================================
# ONE ψ(G) read: the G-slot store and the centroid faces (loader tables
# 2026-09-23, route G).
# ===========================================================================

class ParentPsiG(NamedTuple):
    """The product of :func:`load_parent_psi_G` — one pass over WFN.h5.

    ``psi_G``        ``(n_k, nb_c, ns, ngk_c)`` c128 at
                     ``P(None, None, None, ('x','y'))`` — every band of one
                     ``ngk_c/P`` G-slot slice per rank (``placement='device'``);
                     else ``None``.
    ``host_tile``    this process's ``(n_k, nb_c, ns, ngk_c/P)`` slice of the
                     same array on host when ``len(host_tiles) == 1``
                     (``placement='host'``); else ``None``.
    ``sphere_index`` ``(n_k, ngk_c)`` int32, replicated: the flat FFT-box cell
                     of every G slot, ``n_rtot + g`` on a pad slot — THE one
                     table (:func:`common.gvec_fft_box.build_sphere_box_index`).
                     Rank ``p`` owns slots ``[p·ngk_c/P, (p+1)·ngk_c/P)``,
                     ``p = x·P_y + y``.
    ``kvecs_frac``   ``(n_k, 3)`` the loader's k representatives for these rows.
    ``band_range``   the retained store's logical ``[b0, b1)``; bands
                     ``[b1, b0+nb_c)`` are zero. The faces may cover a wider
                     read window when ``store_band_range`` was supplied.
    ``faces``        ``(psi_y, psi_x)`` with the values and extents
                     :func:`common.wfn_transforms.load_centroids_band_chunked`
                     returns, already on the faces: ``psi_y`` at
                     ``PSI_NMU_SPEC`` and ``psi_x`` at ``PSI_MUNT_SPEC`` (1/P;
                     ``wavefunction_bundle.parent_faces`` is then a no-op
                     reshard); ``None`` without centroids.
    ``extra_faces``  tuple of ``(psi_y, psi_x)`` pairs for any
                     ``extra_centroid_families`` sampled in the same WFN pass.
    ``host_tiles``   ``{(x, y): np.ndarray}`` mapping each locally addressable
                     mesh coordinate to its ``(n_k, nb_c, ns, ngk_c/P)`` host
                     tile (``placement='host'``); else ``None``.
    ``conjugated``   ``True`` if host tiles already store ``conj(ψ(G))``.
    ``global_ngk_c`` global padded G-slot extent ``ngk_c`` (0 if inferred from
                     ``psi_G`` or ``sphere_index``).
    """
    psi_G: "jax.Array | None"
    host_tile: "np.ndarray | None"
    sphere_index: jax.Array
    kvecs_frac: np.ndarray
    band_range: tuple
    faces: "tuple | None"
    extra_faces: tuple = ()
    host_tiles: "dict | None" = None
    conjugated: bool = False
    global_ngk_c: int = 0

    def global_shape(self, mesh_xy: Mesh | None = None) -> tuple[int, int, int, int]:
        """Return global ``(n_k, nb_c, ns, ngk_c)`` shape for device or host stores."""
        if self.psi_G is not None:
            return tuple(int(v) for v in self.psi_G.shape)
        tile = None
        if self.host_tiles:
            tile = next(iter(self.host_tiles.values()))
        elif self.host_tile is not None:
            tile = self.host_tile
        if tile is None:
            raise ValueError("ParentPsiG has neither device psi_G nor host tiles")
        nk, nb_c, ns, ngk_l = (int(v) for v in tile.shape)
        if int(self.global_ngk_c) > 0:
            ngk_c = int(self.global_ngk_c)
        elif self.sphere_index is not None:
            ngk_c = int(self.sphere_index.shape[-1])
        elif mesh_xy is not None:
            ngk_c = ngk_l * int(mesh_xy.size)
        else:
            ngk_c = ngk_l * max(1, len(self.host_tiles) if self.host_tiles else 1)
        return (nk, nb_c, ns, ngk_c)

    def local_host_tiles(self, mesh_xy: Mesh) -> dict:
        """Return ``{(x, y): tile}`` for every locally addressable device in ``mesh_xy``."""
        if self.host_tiles is not None:
            return self.host_tiles
        if self.host_tile is not None:
            coords = _mesh_device_coords(mesh_xy)
            if len(coords) != 1:
                raise ValueError(
                    "ParentPsiG.local_host_tiles: single host_tile cannot serve "
                    f"{len(coords)} local devices; use host_tiles.")
            xy = next(iter(coords.values()))
            return {xy: self.host_tile}
        raise ValueError("ParentPsiG holds no host tiles")

    def release(self) -> None:
        """Release host tile buffers held by this ParentPsiG immediately."""
        if isinstance(self.host_tiles, dict):
            self.host_tiles.clear()


def _pad_sphere_index(sphere_index: np.ndarray, width: int, n_rtot: int) -> np.ndarray:
    """Widen the loader's sphere index to a G-slot carrier (pads ``n_rtot + g``)."""
    nk, ngk = sphere_index.shape
    out = np.broadcast_to(n_rtot + np.arange(width, dtype=np.int64),
                          (nk, width)).astype(np.int32)
    out[:, :ngk] = sphere_index
    return out


@lru_cache(maxsize=64)
def _gslot_zeros_kernel(mesh: Mesh, shapes: tuple, specs: tuple):
    """Cached sharded zero initializer for G-slot accumulators and store."""
    out_sh = tuple(NamedSharding(mesh, s) for s in specs)
    if len(shapes) == 1:
        shape = shapes[0]

        @partial(jax.jit, out_shardings=out_sh[0])
        def _zeros_one():
            return jnp.zeros(shape, jnp.complex128)

        return _zeros_one

    @partial(jax.jit, out_shardings=out_sh)
    def _zeros_many():
        return tuple(jnp.zeros(sh, jnp.complex128) for sh in shapes)

    return _zeros_many


_FFT_BOX_TILE_BYTES = 128 * 2**20


def _should_use_fft_face_sampling(
    fft_grid: tuple[int, int, int],
    lattice: tuple[int, int, int],
    mu_pad: int,
    ngk_src: int,
    *,
    force_mode: str | None = None,
) -> bool:
    """Return True for on-grid pruned 3D IFFT, False for off-grid ES-NUFFT.

    Both paths route strictly through :class:`common.sphere_fft.SphereBoxPlan`
    (pruned 3D IFFT + gather when ``tuple(lattice) == tuple(fft_grid)``, and
    Barnett ES Type-2 NUFFT via :meth:`SphereBoxPlan.to_points` otherwise).
    Direct-DFT evaluation is permanently retired.
    """
    grid = tuple(int(v) for v in fft_grid)
    lat = tuple(int(v) for v in lattice)
    if force_mode == "dft":
        raise ValueError(
            "_gslot_face_kernel: force_mode='dft' is retired; all centroid families "
            "route through common.sphere_fft.SphereBoxPlan (3D IFFT / ES-NUFFT)"
        )
    if lat != grid:
        if force_mode == "fft":
            raise ValueError(
                f"_gslot_face_kernel: force_mode='fft' requires lattice {lat} == fft_grid {grid}"
            )
        return False
    if force_mode == "fft":
        return True
    if force_mode is not None:
        raise ValueError(
            f"_gslot_face_kernel: unknown force_mode {force_mode!r}; want None or 'fft'"
        )
    return int(ngk_src) > 0


def _normalize_gslot_families(families: tuple) -> tuple[tuple[int, int, int, tuple[int, int, int]], ...]:
    """Canonicalize centroid family specs to 4-tuples ``(mu_pad, ns_s, ns_o, lattice)``.

    Also accepts legacy 5-tuples ``(mu_pad, _ignored_mu_t, ns_s, ns_o, lattice)``
    from direct-DFT callers/tests while discarding the dead ``mu_t`` slot so
    :func:`_gslot_face_kernel` never fragments its ``@lru_cache`` on tile bytes.
    """
    out = []
    for entry in families:
        if len(entry) == 4:
            mu_pad, ns_s, ns_o, lat = entry
        elif len(entry) == 5:
            mu_pad, _ignored_mu_t, ns_s, ns_o, lat = entry
        else:
            raise ValueError(
                f"_gslot_face_kernel: expected 4-tuple (mu_pad, ns_s, ns_o, lattice) "
                f"(or legacy 5-tuple); got {entry!r}"
            )
        out.append((int(mu_pad), int(ns_s), int(ns_o), tuple(int(v) for v in lat)))
    return tuple(out)


@lru_cache(maxsize=64)
def _gslot_face_kernel_cached(mesh: Mesh, fft_grid: tuple, nk: int, bc_w: int, ns: int,
                              ngk_c: int, families: tuple = (), ngk_in: int | None = None,
                              single_face: bool = False, force_mode: str | None = None,
                              sphere_tx=None):
    """Cached implementation of :func:`_gslot_face_kernel` on canonical 4-tuple families."""
    import lxkit
    from common.gvec_fft_box import refuse_residue_overflow
    from common.sphere_fft import SphereBoxPlan, active_sphere_plan

    nx, ny, nz = (int(v) for v in fft_grid)
    fft_grid_i = (nx, ny, nz)
    for _, _, _, lat in families:
        refuse_residue_overflow(fft_grid_i, lat, "_gslot_face_kernel")
    n_rtot = nx * ny * nz
    XY = ('x', 'y')
    P_ = int(mesh.size)
    py = int(mesh.shape['y'])
    px = int(mesh.shape['x'])
    if px != py:
        raise ValueError(f"_gslot_face_kernel: mesh {px}x{py} is not square")
    ngk_src = ngk_c if ngk_in is None else int(ngk_in)
    bc_loc = bc_w // P_
    n_fam = len(families)

    fft_fam_indices = tuple(
        i for i, (mu_pad, _, _, lat) in enumerate(families)
        if _should_use_fft_face_sampling(
            fft_grid_i, lat, mu_pad, ngk_src, force_mode=force_mode)
    )
    offgrid_fam_indices = tuple(
        i for i in range(n_fam) if i not in fft_fam_indices
    )

    eff_plan = None
    rbox_plan = None
    ov_n_rtot = n_rtot
    if n_fam:
        cand_tx = sphere_tx if sphere_tx is not None else active_sphere_plan(fft_grid_i)
        if cand_tx is not None and tuple(int(v) for v in cand_tx.fft_grid) == fft_grid_i:
            eff_plan = cand_tx
        else:
            eff_plan = SphereBoxPlan.full(fft_grid_i)
        if fft_fam_indices:
            rbox_plan = eff_plan.plan_to_rbox(
                axes=(-3, -2, -1), norm="ortho", mesh=mesh, dtype=jnp.complex128)
        if offgrid_fam_indices:
            from centroid import es_nufft
            ov_grid = es_nufft.oversampled_grid(eff_plan.mode_bounds, w=8, sigma=2.0)
            ov_n_rtot = int(np.prod(ov_grid))

    def local(psi, sidx, kvecs, b0, *face_args):
        rw = face_args[:2 * n_fam]
        accs_list = list(face_args[2 * n_fam:])
        z = jnp.int32(0)

        if n_fam:
            sidx_src = sidx[:, :ngk_src]
            sidx_box = eff_plan.compact_box_index(sidx_src)

        # On-grid families: shared pruned SphereBoxPlan 3D IFFT + gather on band-sharded ψ.
        if fft_fam_indices:
            grid_f = jnp.asarray(fft_grid_i, dtype=jnp.float64)
            fft_cflats = []
            fft_rfracs = []
            fft_weights = []
            fft_mu_pads = []
            for i in fft_fam_indices:
                mu_pad = int(families[i][0])
                r_i = rw[2 * i][:mu_pad]
                w_i = rw[2 * i + 1][:mu_pad]
                rx = jnp.mod(r_i[:, 0], nx)
                ry = jnp.mod(r_i[:, 1], ny)
                rz = jnp.mod(r_i[:, 2], nz)
                fft_cflats.append(((rx * ny + ry) * nz + rz).astype(jnp.int32))
                fft_rfracs.append(r_i.astype(jnp.float64) / grid_f[None, :])
                fft_weights.append(w_i)
                fft_mu_pads.append(mu_pad)
            fft_cflats_t = tuple(fft_cflats)
            fft_rfracs_t = tuple(fft_rfracs)
            fft_weights_t = tuple(fft_weights)
            fft_mu_pads_t = tuple(fft_mu_pads)

            max_ns_fft = max(int(families[i][1]) for i in fft_fam_indices)
            n_bs = bc_loc * max_ns_fft
            bs_tile = max(1, min(n_bs, _FFT_BOX_TILE_BYTES // max(1, 16 * n_rtot)))
            n_bs_tiles = (n_bs + bs_tile - 1) // bs_tile
            n_bs_pad = n_bs_tiles * bs_tile

            if single_face:
                fft_acc_init = tuple(accs_list[i] for i in fft_fam_indices)
            else:
                fft_acc_init = tuple(
                    v for i in fft_fam_indices for v in (accs_list[2 * i], accs_list[2 * i + 1])
                )

            def one_k_fft(carry, kk):
                sidx_k_2d = jax.lax.dynamic_slice_in_dim(sidx_box, kk, 1, axis=0)
                kv = kvecs[kk]
                psi_k = psi[kk] if max_ns_fft == ns else psi[kk, :, :max_ns_fft, :]
                if n_bs_tiles == 1:
                    compact_box = eff_plan.scatter_to_compact(
                        psi_k[None], sidx_k_2d, compact_index=True)
                    rbox = rbox_plan(compact_box).reshape(n_bs, n_rtot)
                    gathered = tuple(
                        jnp.take(rbox, cf, axis=1, mode='clip') for cf in fft_cflats_t
                    )
                else:
                    psi_flat = psi_k.reshape(n_bs, ngk_src)
                    if n_bs_pad > n_bs:
                        psi_flat = jnp.pad(psi_flat, ((0, n_bs_pad - n_bs), (0, 0)))
                    psi_tiles = psi_flat.reshape(n_bs_tiles, 1, bs_tile, 1, ngk_src)

                    def _ifft_tile(p_tile):
                        compact_t = eff_plan.scatter_to_compact(
                            p_tile, sidx_k_2d, compact_index=True)
                        rbox_t = rbox_plan(compact_t).reshape(bs_tile, n_rtot)
                        return tuple(
                            jnp.take(rbox_t, cf, axis=1, mode='clip') for cf in fft_cflats_t
                        )

                    gathered_tiles = jax.lax.map(_ifft_tile, psi_tiles)
                    gathered = tuple(
                        gt.reshape(n_bs_pad, mp)[:n_bs]
                        for gt, mp in zip(gathered_tiles, fft_mu_pads_t)
                    )

                out_accs = []
                for idx_f, fam_i in enumerate(fft_fam_indices):
                    mu_pad, ns_s, ns_o, _ = families[fam_i]
                    ay = carry[idx_f] if single_face else carry[2 * idx_f]
                    ax_ = None if single_face else carry[2 * idx_f + 1]
                    u_i = gathered[idx_f].reshape(bc_loc, max_ns_fft, mu_pad)
                    if ns_s < max_ns_fft:
                        u_i = u_i[:, :ns_s, :]
                    bloch_i = (
                        jnp.exp(2j * jnp.pi * jnp.sum(kv[None, :] * fft_rfracs_t[idx_f], axis=-1))
                        * fft_weights_t[idx_f]
                    )
                    X_band = u_i * bloch_i[None, None, :]
                    Xs = (
                        X_band if P_ == 1
                        else lxkit.all_to_all(X_band, XY, split_axis=2, concat_axis=0, tiled=True)
                    )
                    Xy = to_transpose_partner(Xs, px)
                    if ns_o > ns_s:
                        Xy = jnp.pad(Xy, ((0, 0), (0, ns_o - ns_s), (0, 0)))
                    out_accs.append(jax.lax.dynamic_update_slice(ay, Xy[None], (kk, b0, z, z)))
                    if not single_face:
                        Xx = jnp.conj(Xs)
                        if ns_o > ns_s:
                            Xx = jnp.pad(Xx, ((0, 0), (0, ns_o - ns_s), (0, 0)))
                        out_accs.append(jax.lax.dynamic_update_slice(ax_, Xx[None], (kk, b0, z, z)))
                return tuple(out_accs), None

            fft_accs_out, _ = jax.lax.scan(
                one_k_fft, fft_acc_init, jnp.arange(nk, dtype=jnp.int32), unroll=1)
            for idx_f, fam_i in enumerate(fft_fam_indices):
                if single_face:
                    accs_list[fam_i] = fft_accs_out[idx_f]
                else:
                    accs_list[2 * fam_i] = fft_accs_out[2 * idx_f]
                    accs_list[2 * fam_i + 1] = fft_accs_out[2 * idx_f + 1]

        # Off-grid families (lattice != fft_grid): SphereBoxPlan.to_points (Barnett ES-NUFFT)
        # on band-sharded ψ BEFORE the band -> G all-to-all (zero direct-DFT GEMMs).
        if offgrid_fam_indices:
            off_rmu = []
            off_rfracs = []
            off_weights = []
            off_lats = []
            off_mu_pads = []
            for i in offgrid_fam_indices:
                mu_pad = int(families[i][0])
                lat = tuple(int(v) for v in families[i][3])
                r_i = rw[2 * i][:mu_pad]
                w_i = rw[2 * i + 1][:mu_pad]
                lat_f = jnp.asarray(lat, dtype=jnp.float64)
                off_rmu.append(r_i)
                off_rfracs.append(r_i.astype(jnp.float64) / lat_f[None, :])
                off_weights.append(w_i)
                off_lats.append(lat)
                off_mu_pads.append(mu_pad)
            off_rmu_t = tuple(off_rmu)
            off_rfracs_t = tuple(off_rfracs)
            off_weights_t = tuple(off_weights)
            off_lats_t = tuple(off_lats)
            off_mu_pads_t = tuple(off_mu_pads)

            max_ns_off = max(int(families[i][1]) for i in offgrid_fam_indices)
            n_bs_off = bc_loc * max_ns_off
            bs_tile_off = max(1, min(n_bs_off, _FFT_BOX_TILE_BYTES // max(1, 16 * ov_n_rtot)))
            n_bs_tiles_off = (n_bs_off + bs_tile_off - 1) // bs_tile_off

            if single_face:
                off_acc_init = tuple(accs_list[i] for i in offgrid_fam_indices)
            else:
                off_acc_init = tuple(
                    v for i in offgrid_fam_indices for v in (accs_list[2 * i], accs_list[2 * i + 1])
                )

            def one_k_offgrid(carry, kk):
                sidx_k_2d = jax.lax.dynamic_slice_in_dim(sidx_box, kk, 1, axis=0)
                kv = kvecs[kk]
                psi_k = psi[kk] if max_ns_off == ns else psi[kk, :, :max_ns_off, :]
                out_accs = []
                for idx_o, fam_i in enumerate(offgrid_fam_indices):
                    mu_pad, ns_s, ns_o, _ = families[fam_i]
                    ay = carry[idx_o] if single_face else carry[2 * idx_o]
                    ax_ = None if single_face else carry[2 * idx_o + 1]
                    r_i = off_rmu_t[idx_o]
                    lat_i = off_lats_t[idx_o]
                    psi_fam = psi_k if ns_s == max_ns_off else psi_k[:, :ns_s, :]
                    n_bs_f = bc_loc * ns_s
                    if n_bs_tiles_off == 1 or n_bs_f <= bs_tile_off:
                        u_i = eff_plan.to_points(
                            psi_fam[None], sidx_k_2d, r_mu=r_i, lattice=lat_i,
                            norm="ortho", mesh=mesh, compact_index=True,
                        )[0]
                    else:
                        n_tiles_f = (n_bs_f + bs_tile_off - 1) // bs_tile_off
                        n_pad_f = n_tiles_f * bs_tile_off
                        psi_flat = psi_fam.reshape(n_bs_f, ngk_src)
                        if n_pad_f > n_bs_f:
                            psi_flat = jnp.pad(psi_flat, ((0, n_pad_f - n_bs_f), (0, 0)))
                        psi_tiles = psi_flat.reshape(n_tiles_f, 1, bs_tile_off, 1, ngk_src)

                        def _nufft_tile(p_tile, _r=r_i, _lat=lat_i):
                            return eff_plan.to_points(
                                p_tile, sidx_k_2d, r_mu=_r, lattice=_lat,
                                norm="ortho", mesh=mesh, compact_index=True,
                            )

                        u_tiles = jax.lax.map(_nufft_tile, psi_tiles)
                        u_i = u_tiles.reshape(n_pad_f, off_mu_pads_t[idx_o])[:n_bs_f].reshape(
                            bc_loc, ns_s, mu_pad)

                    bloch_i = (
                        jnp.exp(2j * jnp.pi * jnp.sum(kv[None, :] * off_rfracs_t[idx_o], axis=-1))
                        * off_weights_t[idx_o]
                    )
                    X_band = u_i * bloch_i[None, None, :]
                    Xs = (
                        X_band if P_ == 1
                        else lxkit.all_to_all(X_band, XY, split_axis=2, concat_axis=0, tiled=True)
                    )
                    Xy = to_transpose_partner(Xs, px)
                    if ns_o > ns_s:
                        Xy = jnp.pad(Xy, ((0, 0), (0, ns_o - ns_s), (0, 0)))
                    out_accs.append(jax.lax.dynamic_update_slice(ay, Xy[None], (kk, b0, z, z)))
                    if not single_face:
                        Xx = jnp.conj(Xs)
                        if ns_o > ns_s:
                            Xx = jnp.pad(Xx, ((0, 0), (0, ns_o - ns_s), (0, 0)))
                        out_accs.append(jax.lax.dynamic_update_slice(ax_, Xx[None], (kk, b0, z, z)))
                return tuple(out_accs), None

            off_accs_out, _ = jax.lax.scan(
                one_k_offgrid, off_acc_init, jnp.arange(nk, dtype=jnp.int32), unroll=1)
            for idx_o, fam_i in enumerate(offgrid_fam_indices):
                if single_face:
                    accs_list[fam_i] = off_accs_out[idx_o]
                else:
                    accs_list[2 * fam_i] = off_accs_out[2 * idx_o]
                    accs_list[2 * fam_i + 1] = off_accs_out[2 * idx_o + 1]

        if ngk_src < ngk_c:
            psi = jnp.pad(psi, ((0, 0), (0, 0), (0, 0), (0, ngk_c - ngk_src)))
        # (nk, bc_w/P, ns, ngk_c) → (nk, bc_w, ns, ngk_l): the one all-to-all.
        g = lxkit.all_to_all(psi, XY, split_axis=3, concat_axis=1, tiled=True)
        return (g, *accs_list)

    rep = P()
    acc_specs = ((PSI_NMU_ACC_SPEC,) if single_face else (PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC)) * n_fam
    in_specs = (
        (P(None, XY, None, None), rep, rep, rep)
        + (rep, rep) * n_fam
        + acc_specs
    )
    out_specs = (P(None, None, None, XY),) + acc_specs
    fn = shard_map(
        local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
    n_accs = n_fam if single_face else 2 * n_fam
    donate = tuple(range(4 + 2 * n_fam, 4 + 2 * n_fam + n_accs))
    return jax.jit(fn, donate_argnums=donate)


def _gslot_face_kernel(mesh: Mesh, fft_grid: tuple, nk: int, bc_w: int, ns: int,
                       ngk_c: int, families: tuple = (), ngk_in: int | None = None,
                       single_face: bool = False, force_mode: str | None = None,
                       sphere_tx=None):
    """Band-sharded ψ chunk → G-slot chunk (+ centroid sampling into 0+ face families).

    ``families`` is a tuple of ``(mu_pad, n_spin_sample, n_spin_out, lattice)``
    (legacy 5-tuples with an ignored ``mu_t`` second element are normalized to
    4-tuples before cache lookup so tile-byte choices never fragment the cache).
    Every family routes through :class:`common.sphere_fft.SphereBoxPlan` on each
    rank's band-sharded G-sphere BEFORE the ``band -> G`` all-to-all:

    * On-grid families (``lattice == fft_grid``) share ONE pruned 3D IFFT
      (``SphereBoxPlan.plan_to_rbox(..., norm='ortho')``) + centroid gather.
    * Off-grid families (``lattice != fft_grid``) route through
      :meth:`SphereBoxPlan.to_points` (oversampled pruned 3D IFFT + Barnett ES
      Type-2 NUFFT, ``< 1e-13`` in ``complex128``).
    """
    fam_norm = _normalize_gslot_families(families)
    fft_grid_i = tuple(int(v) for v in fft_grid)
    ngk_in_norm = None if ngk_in is None else int(ngk_in)
    return _gslot_face_kernel_cached(
        mesh, fft_grid_i, int(nk), int(bc_w), int(ns), int(ngk_c),
        fam_norm, ngk_in=ngk_in_norm, single_face=bool(single_face),
        force_mode=force_mode, sphere_tx=sphere_tx,
    )


_gslot_face_kernel.cache_clear = _gslot_face_kernel_cached.cache_clear
_gslot_face_kernel.cache_info = _gslot_face_kernel_cached.cache_info


@lru_cache(maxsize=64)
def _gslot_faces_kernel(mesh: Mesh, single_face: bool = False):
    """The 1/P accumulators on the two faces: k-streamed leading-axis ``all_to_all``.

    ψ_y ``(nk, n, s, μ_YX)`` → ``PSI_NMU_SPEC`` (bands split over x, the x
    slices of each y tile joined); ψ_x ``(nk, n, s, μ_XY)`` → bands split
    over y, the y slices of each x tile joined, then the local transpose to
    ``PSI_MUNT_SPEC`` fused inside the ``k`` scan so no full-face intermediate
    ``fx`` or non-leading ``all_to_all`` repack buffer is materialized.
    """
    import lxkit
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])

    def _stream_ay(ay):
        if px == 1:
            return ay
        nk = int(ay.shape[0])

        def _one_k(_, k):
            ak = jax.lax.dynamic_slice_in_dim(ay, k, 1, axis=0)[0]
            return None, lxkit.all_to_all(ak, "x", split_axis=0, concat_axis=2, tiled=True)

        _, fy = jax.lax.scan(_one_k, None, jnp.arange(nk, dtype=jnp.int32), unroll=1)
        return fy

    def _stream_ax(ax_):
        nk = int(ax_.shape[0])

        def _one_k(_, k):
            ak = jax.lax.dynamic_slice_in_dim(ax_, k, 1, axis=0)[0]
            fk = (
                ak if py == 1
                else lxkit.all_to_all(ak, "y", split_axis=0, concat_axis=2, tiled=True)
            )
            return None, jnp.transpose(fk, (2, 0, 1))

        _, fx_t = jax.lax.scan(_one_k, None, jnp.arange(nk, dtype=jnp.int32), unroll=1)
        return fx_t

    if single_face:
        fn = shard_map(_stream_ay, mesh=mesh, in_specs=PSI_NMU_ACC_SPEC,
                       out_specs=PSI_NMU_SPEC, check_vma=False)
        return jax.jit(fn, donate_argnums=(0,))

    def local(ay, ax_):
        return _stream_ay(ay), _stream_ax(ax_)

    fn = shard_map(local, mesh=mesh, in_specs=(PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC),
                   out_specs=(PSI_NMU_SPEC, PSI_MUNT_SPEC), check_vma=False)
    return jax.jit(fn, donate_argnums=(0, 1))


@lru_cache(maxsize=64)
def _gslot_insert_kernel(mesh: Mesh, n_copy: int):
    """Slice ``n_copy`` bands from a G-slot chunk and insert into ``store``."""
    spec = NamedSharding(mesh, P(None, None, None, ('x', 'y')))

    @partial(jax.jit, donate_argnums=(0,), out_shardings=spec)
    def insert(store, chunk, src_b0, dst_b0):
        z = jnp.int32(0)
        part = (chunk if int(chunk.shape[1]) == n_copy
                else jax.lax.dynamic_slice_in_dim(chunk, src_b0, n_copy, axis=1))
        return jax.lax.dynamic_update_slice(store, part, (z, dst_b0, z, z))
    return insert


def load_parent_psi_G(
    *,
    wfn,
    mesh_xy: Mesh,
    meta,
    band_range: tuple[int, int],
    band_chunk: int,
    centroid_indices=None,
    centroid_lattice=None,
    extra_centroid_families=(),
    on_chunk=None,
    on_g_chunk=None,
    on_g_chunk_observe=None,
    on_face_accs=None,
    placement: str = "device",
    store_conj: bool = False,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    k_domain: str = "ibz",
    mu_tile_bytes: int = 256 * 2**20,
    store_band_range: tuple[int, int] | None = None,
    single_face: bool = False,
    show_progress: bool | None = None,
    print_fn=print,
    room_bytes: int | None = None,
) -> ParentPsiG:
    """Read ψ(G) of the raw parents ONCE; return the G-slot store and the faces.

    Each band chunk is read band-sharded (the loader's one collective union
    read, ``WfnLoader.load``), sampled at one or more centroid families by
    pruned 3D IFFT / ES-NUFFT (:class:`common.sphere_fft.SphereBoxPlan`), moved
    to G slots by one all-to-all, and then either kept on device
    (``placement='device'``), copied to this process's host tile (``'host'``,
    the streaming case), or dropped (``'none'``: faces only).  Nothing is read
    twice and nothing goes device → host → device.  ``mu_tile_bytes`` is
    retained as a legacy keyword argument and ignored (direct-DFT centroid
    tiling has been retired).

    ``extra_centroid_families`` is an optional sequence of dicts
    ``{"meta", "centroid_indices", "centroid_lattice"?, "n_spin_sample"?}``
    sampled alongside the primary family in the same WFN read and all-to-all;
    their finished ``(psi_y, psi_x)`` pairs are returned on ``extra_faces``.
    ``on_chunk(lo, wc, chunk)`` is optionally invoked right after each band
    chunk is read (e.g. to retain occupied bands for Hartree in the same pass).
    """
    from common import timing
    from common.collectives import (
        device_put_process_local,
        device_put_process_local_cached,
        device_put_process_tiles,
    )
    from common.wfn_transforms import (
        load_psi_gflat_padded, _centroid_sampling_geometry,
        _centroid_sampling_shardings, _centroid_face_kernels,
        _finish_centroid_faces)
    from runtime.padding import padded_axis, mesh_divisor

    if placement not in ("device", "host", "none"):
        raise ValueError(
            f"load_parent_psi_G: placement must be 'device', 'host' or "
            f"'none'; got {placement!r}")
    loader = wfn
    P_ = int(mesh_divisor(mesh_xy))
    fft_grid = tuple(int(v) for v in meta.fft_grid)
    n_rtot = int(np.prod(fft_grid))
    b0, b1 = (int(v) for v in band_range)
    keep0, keep1 = ((b0, b1) if store_band_range is None else
                    tuple(int(v) for v in store_band_range))
    if not b0 <= keep0 < keep1 <= b1:
        raise ValueError(
            f"load_parent_psi_G: retained bands {(keep0, keep1)} must be "
            f"a nonempty interval inside read bands {(b0, b1)}")
    w = padded_axis(int(band_chunk), P_, name="ψ(G) band chunk").carrier
    nb_c = padded_axis(b1 - b0, P_, name="ψ(G) band carrier").carrier
    nb_keep = padded_axis(keep1 - keep0, P_, name="ψ(G) retained bands").carrier
    g_axis = padded_axis(int(loader.ngkmax), P_, name="ψ(G) G-slot carrier")
    ngk_c = g_axis.carrier
    ngk_l = ngk_c // P_
    k_spec = "ibz" if k_domain == "ibz" else "full_bz"
    nk = int(loader.nkpts) if k_spec == "ibz" else int(meta.nk_tot)

    sidx_np = _pad_sphere_index(loader.box_index(k=k_spec), ngk_c, n_rtot)
    kvecs = loader.kvecs(k=k_spec)
    rep = NamedSharding(mesh_xy, P())
    sidx = device_put_process_local(sidx_np, NamedSharding(mesh_xy, P(None, None)))
    kvecs_dev = device_put_process_local(kvecs, NamedSharding(mesh_xy, P(None, None)))
    ns = int(meta.nspinor) if bispinor else int(loader.nspinor)

    raw_families = []
    if centroid_indices is not None:
        raw_families.append((meta, centroid_indices, centroid_lattice, ns, int(meta.nspinor)))
    for fam in extra_centroid_families:
        m_f = fam["meta"]
        if tuple(int(v) for v in m_f.fft_grid) != fft_grid:
            raise ValueError(
                "load_parent_psi_G: centroid family FFT grids differ: "
                f"{tuple(int(v) for v in m_f.fft_grid)} vs {fft_grid}")
        ns_s = int(fam.get("n_spin_sample", ns))
        ns_o = int(m_f.nspinor)
        if not (1 <= ns_s <= ns and ns_s <= ns_o):
            raise ValueError(
                f"load_parent_psi_G: invalid spinor sample/out ({ns_s}, {ns_o}) for ns={ns}")
        raw_families.append((m_f, fam["centroid_indices"], fam.get("centroid_lattice"), ns_s, ns_o))

    single_face = bool(single_face)
    with_faces = bool(raw_families)
    out_Y = NamedSharding(mesh_xy, PSI_NMU_SPEC)
    out_X = None if single_face else NamedSharding(mesh_xy, PSI_MUNT_SPEC)
    fam_specs, rw_args, finishes = [], [], []
    nyquist_checked = False
    for m_f, c_f, lat_f, ns_s, ns_o in raw_families:
        (_, _, _, _, _, _, _, mu_basis, mu_active_mask, n_rmu, cidx_np, _) = (
            _centroid_sampling_geometry(
                (b0, b0 + nb_c), c_f, k_spec, m_f, None, False, None, loader))
        (_, _, _, _, _, _, stage_Y, stage_X, mu_pad, _) = (
            _centroid_sampling_shardings(mesh_xy, m_f, mu_basis, n_rmu, loader))
        declared = {tuple(int(v) for v in m) for m in (
            getattr(mu_basis, "lattice", None), lat_f) if m is not None}
        if len(declared) != 1:
            raise ValueError(
                f"GATE centroid_lattice_ambiguous: got: lattices "
                f"{sorted(declared)} for the centroid rows of load_parent_psi_G; "
                "want: exactly one lattice (meta.mu_basis.lattice, or "
                "centroid_lattice= for rows without a bundle); why: rows are "
                "positions only on their lattice; fix: pass the bundle's "
                "lattice once.")
        lattice, = declared
        if tuple(lattice) != fft_grid and not nyquist_checked:
            from common.gvec_fft_box import refuse_nyquist_slots
            refuse_nyquist_slots(sidx_np, fft_grid, "load_parent_psi_G")
            nyquist_checked = True
        mu_pad = int(mu_pad)
        if mu_pad % P_:
            raise ValueError(
                f"load_parent_psi_G: the centroid carrier {mu_pad} does not "
                f"divide over the {P_} ranks the face accumulators reduce onto")
        r_mu = np.zeros((mu_pad, 3), dtype=np.int32)
        r_mu[:n_rmu] = cidx_np
        w_mu = np.zeros((mu_pad,), dtype=np.float64)
        w_mu[:n_rmu] = 1.0 if mu_active_mask is None else mu_active_mask
        rw_args.extend((
            device_put_process_local(r_mu, rep),
            device_put_process_local(w_mu, rep),
        ))
        _, finish = _centroid_face_kernels(
            b0, m_f, mu_active_mask, n_rmu, mu_pad, b1 - b0, out_X, out_Y,
            stage_X, stage_Y)
        finishes.append(finish)
        fam_specs.append((mu_pad, int(ns_s), int(ns_o), lattice))
    del mu_tile_bytes  # legacy no-op (direct-DFT centroid tiling retired)
    fam_specs = tuple(fam_specs)

    store = host_tile = None
    gspec_p = P(None, None, None, ('x', 'y'))
    gspec = NamedSharding(mesh_xy, gspec_p)
    # Single-chunk device retention with identical band window reuses g_chunk
    # directly as store (eliminates zero_store + _gslot_insert_kernel executables
    # and a full store copy).
    single_chunk_keep = (
        placement == "device" and nb_c <= w
        and keep0 == b0 and keep1 == b1 and b0 < int(loader.nbands))
    alloc_store = (placement == "device" and not single_chunk_keep)
    zero_shapes, zero_specs = [], []
    for mu_pad, _, ns_o, _ in fam_specs:
        fshape = (nk, nb_c, ns_o, mu_pad)
        if single_face:
            zero_shapes.append(fshape)
            zero_specs.append(PSI_NMU_ACC_SPEC)
        else:
            zero_shapes.extend((fshape, fshape))
            zero_specs.extend((PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC))
    if alloc_store:
        zero_shapes.append((nk, nb_keep, ns, ngk_c))
        zero_specs.append(gspec_p)
    from common.jax_compile_cache import compile_ahead
    from common.wfn_transforms import _EXECUTABLES
    from dataclasses import replace as _replace
    from common.gpu_utils import device_budget_bytes as _dev_budget
    from lxkit import memory as _lx_memory
    from runtime.aot_memory import compiled_price as _compiled_price

    _dev_budget()
    _load_room_bytes = (
        max(0, int(room_bytes)) if room_bytes is not None
        else int(_lx_memory.room(bucketed=False))
    )

    accs = ()
    if zero_shapes:
        stage = ("psi_G_store.gslot.zero_faces_and_store" if (with_faces and alloc_store)
                 else "psi_G_store.gslot.zero_faces" if with_faces
                 else "psi_G_store.gslot.zero_store")
        zero_shardings = tuple(NamedSharding(mesh_xy, sp) for sp in zero_specs)
        local_shapes = tuple(
            tuple(int(s) for s in shd.shard_shape(sh))
            for sh, shd in zip(zero_shapes, zero_shardings))
        total_zero_bytes = sum(
            int(np.prod(ls, dtype=np.int64)) * 16 for ls in local_shapes)
        if total_zero_bytes <= (16 << 20):
            price = _lx_memory.priced(total_zero_bytes, stage, increment=True)
            _lx_memory.admit(stage, price, _load_room_bytes)
            _lx_memory.book(price)
            z_out = tuple(
                device_put_process_tiles(
                    sh, shd, lambda _idx, b=np.zeros(ls, dtype=np.complex128): b)
                for sh, shd, ls in zip(zero_shapes, zero_shardings, local_shapes))
        else:
            zero_kern = _gslot_zeros_kernel(mesh_xy, tuple(zero_shapes), tuple(zero_specs))
            z_out = _priced_executable(zero_kern, (), stage)()
            z_out = (z_out,) if len(zero_shapes) == 1 else z_out
        if alloc_store:
            store = z_out[-1]
            accs = tuple(z_out[:-1])
        else:
            accs = tuple(z_out)

    host_tiles = None
    coords = None
    if placement == "host" and on_g_chunk is None:
        from common.collectives import _advise_hugepage
        coords = _mesh_device_coords(mesh_xy)
        host_tiles = {}
        for xy in coords.values():
            _tile_buf = np.zeros((nk, nb_keep, ns, ngk_l), np.complex128)
            _advise_hugepage(_tile_buf)
            host_tiles[xy] = _tile_buf
        if len(host_tiles) == 1:
            host_tile = next(iter(host_tiles.values()))
    ngk_in = int(loader.ngkmax)
    _sphere_tx = None
    if fam_specs and ngk_in > 0:
        from common.sphere_fft import SphereBoxPlan
        _sphere_tx = SphereBoxPlan.from_box_index(
            sidx_np[:, :ngk_in], fft_grid)
    t_read = t_xform = t_keep = 0.0
    import time as _time

    _ahead_futures: list = []

    def _start_ahead(kern, args):
        abs_args = jax.tree.map(
            lambda a: (
                jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=getattr(a, "sharding", None))
                if isinstance(a, jax.Array) else a
            ),
            args,
        )
        key = (kern, tuple((tuple(a.shape), str(a.dtype), getattr(a, "sharding", None))
                           for a in jax.tree.leaves(abs_args)))
        if key in _EXECUTABLES:
            return key, None
        fut = compile_ahead(kern, *abs_args)
        if fut is not None:
            _ahead_futures.append(fut)
        return key, fut

    def _drain_ahead_futures() -> None:
        from concurrent.futures import wait as _wait_futures
        pending_futs = [
            f for f in _ahead_futures if f is not None and not f.done()
        ]
        if pending_futs:
            _wait_futures(pending_futs)

    def _finish_priced(key, fut, stage, extra=0, *, room_bytes: int | None = None):
        if key not in _EXECUTABLES:
            _EXECUTABLES[key] = fut.result()
        compiled = _EXECUTABLES[key]
        _dev_budget()
        ranks = len(jax.tree.leaves(compiled.output_shardings)[0].device_set)
        face = all(isinstance(s, NamedSharding) and set(jax.tree.leaves(tuple(s.spec)))
                   == set(s.mesh.axis_names) for s in jax.tree.leaves(compiled.output_shardings))
        price = _replace(_compiled_price(compiled=compiled, ranks=ranks, face=face,
                         source=stage, extra=int(extra)), increment=True)
        admit_room = int(room_bytes) if room_bytes is not None else _load_room_bytes
        _lx_memory.admit(stage, price, admit_room)
        _lx_memory.book(price)
        return compiled

    consumers, inserts = {}, {}
    finish_pending = []
    if with_faces:
        try:
            from common.wfn_transforms import _cached_jit
            _convert = _gslot_faces_kernel(mesh_xy, single_face=single_face)
            for i, fin in enumerate(finishes):
                if single_face:
                    def _make_finish_1x(_f=fin):
                        def _finish_centroid_family_1x(y):
                            return _f(_convert(y), None, nk)[0]
                        return jax.jit(_finish_centroid_family_1x, donate_argnums=(0,))
                    _fin_kern = _cached_jit(
                        'centroid_finish_1x', (fin, int(nk), _convert, True), _make_finish_1x)
                    finish_pending.append(_start_ahead(_fin_kern, (accs[i],)))
                else:
                    def _make_finish(_f=fin):
                        def _finish_centroid_family(y, x):
                            return _f(*_convert(y, x), nk)
                        return jax.jit(_finish_centroid_family, donate_argnums=(0, 1))
                    _fin_kern = _cached_jit(
                        'centroid_finish', (fin, int(nk), _convert, (0, 1)), _make_finish)
                    finish_pending.append(_start_ahead(_fin_kern, (accs[2 * i], accs[2 * i + 1])))
        except BaseException:
            _drain_ahead_futures()
            raise
    zero_i32 = device_put_process_local_cached(np.int32(0), rep)
    pending = None
    pending_host = None

    def _drain_pending_host() -> float:
        nonlocal pending_host
        if pending_host is None:
            return 0.0
        _g_prev, _shards_prev, _src_prev, _dst_prev, _d2h_started = pending_host
        pending_host = None
        _tk0 = _time.perf_counter()
        try:
            from common.collectives import (
                _dynamic_slice_dim,
                _parallel_copy_2d,
                _pinned_burst_cap,
                _strip_schedule,
            )
            with timing.section("psi_G_store.gslot.keep"):
                _strip_cap_per_dev = max(
                    1, min(64 << 20, _pinned_burst_cap() // max(1, len(_shards_prev)))
                )
                for _xy, _buf in _shards_prev:
                    _dst_view = host_tiles[_xy][:, _dst_prev]
                    _is_cpu = (
                        not isinstance(_buf, jax.Array)
                        or getattr(
                            next(iter(_buf.devices()), None), "platform", "cpu"
                        ) == "cpu"
                    )
                    if (
                        _d2h_started
                        or _is_cpu
                        or int(getattr(_buf, "nbytes", 0)) <= _strip_cap_per_dev
                    ):
                        _arr = np.asarray(_buf)[:, _src_prev]
                        _parallel_copy_2d(
                            _dst_view,
                            _arr,
                            conj=bool(store_conj),
                        )
                    else:
                        # Bounded D2H strip copy (<= 64 MiB / device, <= _pinned_burst_cap()
                        # across all local devices) so chunks larger than 512 MiB never
                        # expand PJRT's non-shrinking pinned host BFC pool.
                        _nk_s, _wb_s, _ns_s, _ng_s = (int(v) for v in _buf.shape)
                        _item = int(np.dtype(_buf.dtype).itemsize)
                        _k_slice_bytes = _wb_s * _ns_s * _ng_s * _item
                        if _nk_s > 1 and _k_slice_bytes <= _strip_cap_per_dev:
                            _k_step = max(
                                1, min(_nk_s, _strip_cap_per_dev // max(1, _k_slice_bytes))
                            )
                            for _s0, _keep_from, _d0 in _strip_schedule(_nk_s, _k_step):
                                _sub = _dynamic_slice_dim(_buf, 0, _s0, _k_step)
                                try:
                                    _sub_np = np.asarray(_sub)
                                finally:
                                    if hasattr(_sub, "delete") and not _sub.is_deleted():
                                        _sub.delete()
                                _n_take = _k_step - _keep_from
                                _parallel_copy_2d(
                                    _dst_view[_d0:_d0 + _n_take],
                                    _sub_np[_keep_from:, _src_prev],
                                    conj=bool(store_conj),
                                )
                        else:
                            _b_src0, _b_src1, _ = _src_prev.indices(_wb_s)
                            _nb_sel = max(0, _b_src1 - _b_src0)
                            _b_slice_bytes = _ns_s * _ng_s * _item
                            _b_step = max(
                                1, min(_nb_sel, _strip_cap_per_dev // max(1, _b_slice_bytes))
                            ) if _nb_sel > 0 else 1
                            for _k_i in range(_nk_s):
                                _k_sub = (
                                    _dynamic_slice_dim(_buf, 0, _k_i, 1)
                                    if _nk_s > 1 else _buf
                                )
                                try:
                                    for _s0, _keep_from, _d0 in _strip_schedule(_nb_sel, _b_step):
                                        _b_sub = _dynamic_slice_dim(
                                            _k_sub, 1, _b_src0 + _s0, _b_step
                                        )
                                        try:
                                            _b_np = np.asarray(_b_sub)
                                        finally:
                                            if hasattr(_b_sub, "delete") and not _b_sub.is_deleted():
                                                _b_sub.delete()
                                        _n_take = _b_step - _keep_from
                                        _parallel_copy_2d(
                                            _dst_view[_k_i:_k_i + 1, _d0:_d0 + _n_take],
                                            _b_np[:, _keep_from:],
                                            conj=bool(store_conj),
                                        )
                                finally:
                                    if (
                                        _k_sub is not _buf
                                        and hasattr(_k_sub, "delete")
                                        and not _k_sub.is_deleted()
                                    ):
                                        _k_sub.delete()
        finally:
            if _g_prev is not None and hasattr(_g_prev, "delete") and not _g_prev.is_deleted():
                _g_prev.delete()
            del _g_prev, _shards_prev
        return _time.perf_counter() - _tk0

    _show_progress = (on_g_chunk is None) if show_progress is None else bool(show_progress)
    _chunk_schedule = [
        (lo, min(w, b0 + nb_c - lo))
        for lo in range(b0, b0 + nb_c, w)
        if lo < int(loader.nbands)
    ]
    _n_chunks = len(_chunk_schedule)
    _read_prog = None
    if _show_progress and _n_chunks > 0:
        from common.progress import LoopProgress
        _read_prog = LoopProgress(
            _n_chunks,
            title=f"WFN.h5 band-slab read ({placement})",
            item_name="band chunk",
            max_updates=min(_n_chunks, 10),
            quiet_single=True,
        ).start()

    # Depth-1 async pure-POSIX host read prefetch (overlaps chunk i+1's Lustre preadv
    # behind chunk i's GPU all-to-all + 3D IFFT + D2H/on_g_chunk). Disabled automatically
    # if load_psi_gflat_padded is monkeypatched by tests or if the loader has no contiguous
    # POSIX fast path.
    _read_pf = None
    _pf_tok = None
    _is_unpatched_loader_fn = (
        getattr(load_psi_gflat_padded, "__module__", "") == "common.wfn_transforms"
        and getattr(load_psi_gflat_padded, "__name__", "") == "load_psi_gflat_padded"
    )
    _open_pf = getattr(loader, "open_contig_band_prefetch", None) if _is_unpatched_loader_fn else None
    _chunk_idx = 0
    consumer_pending = None
    insert_pending = None
    try:
        if callable(_open_pf) and _n_chunks > 1:
            _n_loc_pf = max(1, len(mesh_xy.local_devices))
            _chunk_host_bytes = _n_loc_pf * nk * (w // P_) * int(loader.nspinor) * ngk_in * 16
            if _chunk_host_bytes <= (512 << 20):
                _read_pf = _open_pf(
                    k=k_spec,
                    sharding=band_sphere_spec(),
                    bispinor=bispinor,
                    bispinor_lift=bispinor_lift,
                )
        if _read_pf is not None and _n_chunks > 0:
            _lo0, _wc0 = _chunk_schedule[0]
            _pf_tok = _read_pf.submit(_lo0, min(_lo0 + _wc0, b1), pad_to=_wc0)
        for _sched_i, (lo, wc) in enumerate(_chunk_schedule):
            _chunk_idx += 1
            _hi_band = max(lo + 1, min(lo + wc, b1, int(loader.nbands)))
            first, last = max(lo, keep0), min(lo + wc, keep1)
            n_copy = last - first
            chunk_bytes = nk * wc * ns * ngk_c * 16 // P_
            # Overlap XLA compilation of a2a_faces (and insert) with the HDF5 read below.
            consumer_pending = None
            if wc not in consumers:
                kern = _gslot_face_kernel(mesh_xy, fft_grid, nk, wc, ns, ngk_c,
                                          fam_specs, ngk_in=ngk_in,
                                          single_face=single_face,
                                          sphere_tx=_sphere_tx)
                abstract = jax.ShapeDtypeStruct((nk, wc, ns, ngk_in), jnp.complex128,
                    sharding=NamedSharding(mesh_xy, band_sphere_spec()))
                args = (abstract, sidx, kvecs_dev, zero_i32, *rw_args, *accs)
                consumer_pending = _start_ahead(kern, args)
            insert_pending = None
            if alloc_store and n_copy > 0 and (wc, n_copy) not in inserts:
                g_abs = jax.ShapeDtypeStruct((nk, wc, ns, ngk_c), jnp.complex128, sharding=gspec)
                insert_pending = _start_ahead(
                    _gslot_insert_kernel(mesh_xy, n_copy),
                    (store, g_abs, zero_i32, zero_i32))
            t0 = _time.perf_counter()
            with timing.section("psi_G_store.gslot.read"):
                if _read_pf is not None:
                    _cur_tok = _pf_tok
                    _pf_tok = None
                    chunk = None if _cur_tok is None else _read_pf.get(_cur_tok)
                    if _sched_i + 1 < _n_chunks:
                        _lo_n, _wc_n = _chunk_schedule[_sched_i + 1]
                        _pf_tok = _read_pf.submit(_lo_n, min(_lo_n + _wc_n, b1), pad_to=_wc_n)
                else:
                    chunk = load_psi_gflat_padded(
                        loader, (lo, min(lo + wc, b1)), mesh_xy=mesh_xy,
                        bispinor=bispinor, pad_to=wc, k=k_spec,
                        sharding=band_sphere_spec(), bispinor_lift=bispinor_lift)
                if chunk is None:          # wholly past the file's bands: zeros
                    if _read_prog is not None:
                        _read_prog.step(
                            note=f"bands {lo + 1}..{_hi_band} ({_chunk_idx}/{_n_chunks})")
                    continue
            t1 = _time.perf_counter()
            # Depth-1 async D2H drain: previous chunk's GPU FFT + copy_to_host_async
            # overlapped this read; materialize it into host_tiles and drop the
            # device buffer BEFORE finishing any tail-chunk compilation/admission
            # (_finish_priced) or launching the next chunk's GPU kernel so at most
            # two chunks (prev_g_chunk during read, then chunk + g_chunk during FFT)
            # are ever live on device.
            _t_host_drain = _drain_pending_host()
            if consumer_pending is not None:
                consumers[wc] = _finish_priced(
                    *consumer_pending, "psi_G_store.gslot.a2a_faces", extra=chunk_bytes)
                consumer_pending = None
            if insert_pending is not None:
                inserts[(wc, n_copy)] = _finish_priced(
                    *insert_pending, "psi_G_store.gslot.keep", extra=chunk_bytes)
                insert_pending = None
            if on_chunk is not None:
                on_chunk(lo, wc, chunk)
            if pending is not None:
                # Depth-1 throttle: previous chunk's GPU work overlapped this read;
                # drain it now so at most one extra chunk is ever live on device.
                jax.block_until_ready(pending)
                pending = None
            lo_i32 = zero_i32 if lo == b0 else device_put_process_local_cached(np.int32(lo - b0), rep)
            args = (chunk, sidx, kvecs_dev, lo_i32, *rw_args, *accs)
            executable = consumers[wc]
            with timing.section("psi_G_store.gslot.a2a_faces"):
                out = executable(*args)
                g_chunk, accs = out[0], tuple(out[1:])
                del args, chunk, out
            t2 = _time.perf_counter()
            if on_g_chunk_observe is not None:
                on_g_chunk_observe(lo, wc, g_chunk)
            with timing.section("psi_G_store.gslot.keep"):
                if on_g_chunk is not None:
                    g_box = [g_chunk]
                    del g_chunk
                    if on_face_accs is not None and with_faces:
                        on_face_accs(tuple(
                            accs[i] if single_face else accs[2 * i]
                            for i in range(len(fam_specs))
                        ))
                    try:
                        on_g_chunk(lo, wc, g_box)
                    finally:
                        if on_face_accs is not None and with_faces:
                            on_face_accs(None)
                        g_box.clear()
                    g_chunk = None
                    if with_faces:
                        pending = accs
                elif placement != "none" and n_copy > 0:
                    if placement == "device":
                        if single_chunk_keep:
                            store = g_chunk
                            g_chunk = None
                        else:
                            store = inserts[(wc, n_copy)](
                                store, g_chunk,
                                device_put_process_local_cached(np.int32(first - lo), rep),
                                device_put_process_local_cached(np.int32(first - keep0), rep))
                        pending = (store, *accs) if with_faces else store
                    elif placement == "host":
                        from types import SimpleNamespace as _SNS
                        from common.collectives import (
                            _pinned_burst_cap,
                            prefetch_small_shards_to_host_async,
                        )
                        dst = slice(first - keep0, last - keep0)
                        src = slice(first - lo, last - lo)
                        _d2h_started = bool(prefetch_small_shards_to_host_async(g_chunk))
                        if (
                            not _d2h_started
                            and not isinstance(g_chunk, jax.Array)
                            and (chunk_bytes * max(1, len(g_chunk.addressable_shards)))
                            <= _pinned_burst_cap()
                        ):
                            class _SizedProxy:
                                def __init__(self, _d, _nb):
                                    self._d = _d
                                    self.nbytes = _nb

                                def __getattr__(self, name):
                                    return getattr(self._d, name)

                            _proxy = _SNS(addressable_shards=[
                                _SNS(device=sh.device, data=_SizedProxy(sh.data, chunk_bytes))
                                for sh in g_chunk.addressable_shards
                            ])
                            _d2h_started = bool(prefetch_small_shards_to_host_async(_proxy))
                        _pending_shards = [
                            (coords[id(shard.device)], shard.data)
                            for shard in g_chunk.addressable_shards
                        ]
                        pending_host = (g_chunk, _pending_shards, src, dst, _d2h_started)
                        g_chunk = None
                        if with_faces:
                            pending = accs
                elif with_faces:
                    pending = accs
                del g_chunk
            t3 = _time.perf_counter()
            t_read += t1 - t0
            t_xform += max(0.0, (t2 - t1) - _t_host_drain)
            t_keep += _t_host_drain + (t3 - t2)
            if _read_prog is not None:
                _read_prog.step(
                    note=f"bands {lo + 1}..{_hi_band} ({_chunk_idx}/{_n_chunks})")
        t_keep += _drain_pending_host()
    except BaseException:
        if pending_host is not None:
            _g_prev_err = pending_host[0]
            if (_g_prev_err is not None and hasattr(_g_prev_err, "delete")
                    and not _g_prev_err.is_deleted()):
                _g_prev_err.delete()
        pending_host = None
        raise
    finally:
        if _read_pf is not None:
            _read_pf.close()
        _drain_ahead_futures()
    if _read_prog is not None:
        _read_prog.finish()
    finished_faces = []
    if with_faces:
        try:
            for _fin_key, _fin_fut in finish_pending:
                if _fin_fut is not None and _fin_key not in _EXECUTABLES:
                    _EXECUTABLES[_fin_key] = _fin_fut.result()
        finally:
            _drain_ahead_futures()
        _convert = _gslot_faces_kernel(mesh_xy, single_face=single_face)
        accs_mut = list(accs)
        accs = ()
        for i, fin in enumerate(finishes):
            # Donate each family's accumulator buffers on the terminal exchange
            # and clear our references immediately to avoid a 2x face HBM spike.
            if single_face:
                _acc_vals = (accs_mut[i],)
                accs_mut[i] = None
            else:
                _acc_vals = (accs_mut[2 * i], accs_mut[2 * i + 1])
                accs_mut[2 * i] = None
                accs_mut[2 * i + 1] = None
            finished_faces.append(_finish_centroid_faces(
                fin, _acc_vals, nk, convert=_convert, donate=True))
            del _acc_vals
        accs_mut.clear()
    faces = finished_faces[0] if centroid_indices is not None else None
    extra_faces = tuple(finished_faces[1:] if centroid_indices is not None else finished_faces)
    n_fam = len(fam_specs)
    _n_fft_fam = sum(
        1 for mu_pad, _, _, lat in fam_specs
        if _should_use_fft_face_sampling(fft_grid, lat, mu_pad, ngk_in)
    )
    _mode_lbl = (
        "FFT" if _n_fft_fam == n_fam
        else "NUFFT" if _n_fft_fam == 0
        else "FFT/NUFFT"
    )
    dft_tag = ("" if not n_fam else f" + centroid {_mode_lbl}" if n_fam == 1
               else f" + {n_fam}-family centroid {_mode_lbl}")
    print_fn(f"  ψ(G) one-read: {nk} k × {nb_c} bands × {ngk_c} G slots "
             f"({(b1 - b0)} logical) in chunks of {w}; read {t_read:.2f}s, "
             f"all-to-all{dft_tag} {t_xform:.2f}s, keep[{placement}] {t_keep:.2f}s")
    if (keep0, keep1) != (b0, b1):
        print_fn(f"  ψ(G) retained bands [{keep0}, {keep1}) "
                 f"in a {nb_keep}-band carrier; centroid faces keep the read window")
    return ParentPsiG(
        store, host_tile, sidx, kvecs, (keep0, keep1), faces, extra_faces,
        host_tiles=host_tiles,
        conjugated=bool(store_conj and placement == "host" and host_tiles is not None),
        global_ngk_c=int(ngk_c),
    )
