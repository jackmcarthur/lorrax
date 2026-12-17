from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp

from runtime.padding import padded_axis


@dataclass
class Meta:
    rank: int
    n_proc: int
    b_id_0: int
    b_id_1: int
    b_id_2: int
    b_id_3: int
    b_id_4: int               # padded upper bound for the persistent WFN face layouts
    fft_grid: tuple
    cell_volume: float
    n_rtot: int
    n_rmu: int                # logical centroid count from the centroid file (== n_rmu_user)
    npol: int
    nfreq: int
    nspin: int
    nspinor: int
    nspinor_wfnfile: int
    nkx: int
    nky: int
    nkz: int
    nk_tot: int
    n_rmu_padded: int = 0     # runtime centroid carrier: mu_basis.n_packed,
                              # or the canonical suffix-padded extent without
                              # a basis. Writers store n_rmu physical rows.
    b_id_4_user: int = 0      # original user-supplied nband; b_id_4_user == b_id_4 when no pad. Output writers slice to this.
    # ── THE χ / Σ BAND-COUNT SPLIT (2026-08-16) ──────────────────────────
    # Global top of the χ0/W band sum and of the Σ band sum respectively.
    # 0 means "not supplied" and resolves to ``b_id_4`` in __post_init__,
    # which is what every Meta built by hand (psp tools, tests, the
    # bandstructure path) wants and is bit-identical to the pre-split tree.
    #
    # THE RULE, and it is the whole of the bit-identity argument: the LARGER
    # of the two counts takes the PADDED edge ``b_id_4`` verbatim, and only
    # the smaller one takes a literal user value.  When the two are equal —
    # every deck that names only the umbrella — both are ``b_id_4`` and no
    # slice anywhere changes by a single band, pad bands included.
    #
    # NOTE the pad interaction, which is the one genuinely new thing here.
    # ψ(G) is zeroed on ``[b_id_4_user, b_id_4)`` (the mesh pad), so a
    # consumer could historically over-slice into the pad harmlessly.  Bands
    # in ``[min(chi,sigma), b_id_4_user)`` are NOT pad: they are real states
    # with nonzero ψ that the smaller consumer must not sum.  The narrow
    # slice is load-bearing, not decorative.
    b_id_4_chi: int = 0
    b_id_4_sigma: int = 0
    # The run's in-memory centroid order (``common.centroid_basis``):
    # ``n_rmu_padded`` is ITS packed extent and files convert at the I/O
    # seam.  ``None`` (drivers without a symmetry-packed basis) keeps the
    # canonical suffix-padded carrier.
    mu_basis: object = None
    # Current-component basis of the bispinor fits (symmetry_maps.
    # select_current_basis rows; None = Cartesian), resolved once from the
    # physical group by gw_init and read by every current-index consumer.
    current_basis_rows: object = None
    # The dynamic SC run's coarse (semicore) Σ read class
    # (gw.band_partition.CoarseClass), from the DFT ladder by gw_init; None elsewhere.
    coarse_class: object = None
    # The bare transverse exchange Sigma^B of a bispinor run
    # (gw.sigma_x_bispinor), from the deck keys bispinor_transverse_exchange
    # and bispinor_transverse_exchange_skip_bands by gw_init: whether it is
    # added, and how many of the lowest Sigma-window bands (global [0, N))
    # leave its occupied sum.  The defaults are the full term.
    transverse_exchange: bool = True
    transverse_exchange_skip_bands: int = 0
    # Occupation-support metadata populated from WFN occupations by from_system:
    # ``occ_band_full`` is the count of lowest bands uniformly occupied (f == 1)
    # across all spins and k-points; ``occ_band_stop`` is the exclusive upper
    # bound of bands carrying any nonzero occupation weight (|f| > 1e-6).
    # For gapped insulators ``occ_band_full == occ_band_stop == b_id_2`` and
    # ``occupations_are_exact_integer`` is True; for metals
    # ``occ_band_full < occ_band_stop`` gives the exact partially occupied band
    # manifold while ``b_id_2`` remains the ``max(ifmax)`` window anchor.
    occupations_are_exact_integer: bool = True
    occ_band_full: int = -1
    occ_band_stop: int = 0

    @property
    def is_metallic(self) -> bool:
        """True when occupations are fractional or k-varying across the BZ."""
        return (not bool(self.occupations_are_exact_integer)) or (
            int(self.occ_band_full) < int(self.occ_band_stop)
        )

    @property
    def partial_occ_band_range(self) -> tuple[int, int]:
        """Half-open ``(occ_band_full, occ_band_stop)`` range of partially occupied bands."""
        return (int(self.occ_band_full), int(self.occ_band_stop))

    @property
    def mu_solve_extent(self) -> int:
        """μ extent dense solves run at: the whole packed carrier when the
        pads are interleaved per shard, the logical prefix otherwise."""
        if self.mu_basis is not None:
            return self.mu_basis.solve_axis.logical
        return int(self.n_rmu)

    @property
    def mu_active_mask(self):
        """Boolean ``(n_rmu_padded,)`` selector of the real centroid slots."""
        if self.mu_basis is not None:
            return np.asarray(self.mu_basis.active_mask, dtype=bool)
        return np.arange(int(self.n_rmu_padded)) < int(self.n_rmu)

    @property
    def b_id_4_chi_user(self) -> int:
        """LOGICAL (unpadded) top of the χ0/W band sum.

        ``b_id_4_chi`` carries the mesh pad when χ is the larger consumer and
        is literal when it is not; ``b_id_4_user`` is the unpadded max.  The
        min of the two is the count with no pad in it either way, which is
        what a band COUNT means (pad ψ is exactly zero and contributes
        nothing, so it must never appear in an N the physics divides by).
        """
        return min(int(self.b_id_4_chi), int(self.b_id_4_user))

    @property
    def b_id_4_sigma_user(self) -> int:
        """LOGICAL (unpadded) top of the Σ band sum.

        **This is the N the band extrapolation's 0.80/0.90/1.00 fractions are
        of**, and it is deliberately a named property rather than a ``min``
        spelled at each call site: at the call site the difference between
        this, ``b_id_4_user`` (= max(chi, sigma)) and ``b_id_4_chi_user`` is
        invisible on an unsplit deck and 148 bands wide on a split one.
        """
        return min(int(self.b_id_4_sigma), int(self.b_id_4_user))

    def __post_init__(self):
        if not self.b_id_4_chi:
            self.b_id_4_chi = self.b_id_4
        if not self.b_id_4_sigma:
            self.b_id_4_sigma = self.b_id_4
        if self.occ_band_full < 0:
            self.occ_band_full = int(self.b_id_2)
        if self.occ_band_stop <= 0 and self.b_id_2 > 0:
            self.occ_band_stop = int(self.b_id_2)
        self.nelec = self.b_id_2
        self.nb_sigma = self.b_id_3 - self.b_id_0
        self.kgrid = (self.nkx, self.nky, self.nkz)
        self.kgrid_np = np.asarray(self.kgrid, dtype=np.int32)
        self.kgrid_jax = jnp.asarray(self.kgrid_np)
        self.fft_grid_np = np.asarray(self.fft_grid, dtype=np.int32)
        self.fft_grid_jax = jnp.asarray(self.fft_grid_np)
        b0, b1, b2, b3, b4 = (
            self.b_id_0,
            self.b_id_1,
            self.b_id_2,
            self.b_id_3,
            self.b_id_4,
        )
        self.band_edges = (b0, b1, b2, b3, b4)
        # ── There is deliberately NO ``band_ranges`` here ────────────────
        # A ``Meta.band_ranges`` SimpleNamespace (+ a ``band_range(name)``
        # accessor) used to live at this point.  Nothing in src/ or tests/
        # ever read it, and its ``sigma=(b1, b3)`` entry CONTRADICTED the
        # real Σ window — reading it as "the bands ρ is built from" cost
        # workstream N a wrong root-cause attribution.  Deleted (AD).
        # The single source of truth for band windows is
        # ``gw.wavefunction_bundle.BandSlices`` (built from
        # ``meta.band_edges`` in ``gw_jax.py``).  Do not reintroduce a
        # second one here.

    @classmethod
    def from_system(
        cls,
        wfn,
        sym,
        nval: int,
        ncond: int,
        nband: int,
        n_rmu: int,
        bispinor: bool = False,
        nband_chi: int | None = None,
        nband_sigma: int | None = None,
        mesh_xy=None,
        mu_basis=None,
    ):
        rank = jax.process_index()
        rank_topo = np.where(np.asarray(jax.devices()) == rank)
        n_proc = jax.process_count()
        b_id_0 = 0
        # Deck guard: nval counts occupied BANDS, and a spin-restricted
        # scalar WFN (nspinor=1) holds HALF as many of those as the
        # nspinor=2 deck it was ported from (2 electrons per band) — the
        # unhalved nval lands here as a negative b_id_1 and silent nonsense
        # downstream.
        if int(nval) > int(wfn.nelec):
            raise ValueError(
                f"Meta.from_system: nval={int(nval)} valence bands requested "
                f"but the WFN holds only nelec={int(wfn.nelec)} occupied "
                f"bands.  If this deck was ported from an nspinor=2 run to a "
                f"scalar (nspinor=1) WFN, halve its band counts: each scalar "
                f"band holds two electrons.  Fix: nval <= {int(wfn.nelec)}.")
        b_id_1 = int(wfn.nelec - nval)
        # ``b_id_2 = wfn.nelec`` (= max(ifmax)) is the valence-window anchor for
        # legacy band-window slicing (``b_id_1 .. b_id_3``).  Metallic screening
        # and tangential Sigma consume explicit occupation weights across
        # ``[occ_band_full, occ_band_stop)`` rather than a single integer split.
        b_id_2 = int(wfn.nelec)
        b_id_3 = int(wfn.nelec + ncond)
        occ_raw = getattr(wfn, "occs", None)
        ifmax_raw = getattr(wfn, "ifmax", None)
        phys_stop = getattr(wfn, "physical_density_band_stop", None)
        occ_int_attr = getattr(wfn, "occupations_are_exact_integer", None)
        if occ_raw is not None:
            occ_arr = np.asarray(occ_raw, dtype=np.float64)
            if occ_arr.ndim >= 2 and occ_arr.shape[-1] > 0:
                occ_2d = occ_arr.reshape(-1, int(occ_arr.shape[-1]))
                is_one = np.all(np.abs(occ_2d - 1.0) <= 1.0e-6, axis=0)
                occ_band_full = (
                    int(occ_2d.shape[1]) if bool(np.all(is_one)) else int(np.argmin(is_one))
                )
                nz = np.flatnonzero(np.any(np.abs(occ_2d) > 1.0e-6, axis=0))
                occ_band_stop = int(nz[-1]) + 1 if nz.size else 0
                is_binary = bool(
                    np.all((np.abs(occ_2d) <= 1.0e-6) | (np.abs(occ_2d - 1.0) <= 1.0e-6))
                )
                is_uniform = bool(np.all((occ_2d > 0.5) == (occ_2d[:1] > 0.5)))
                inferred_exact_int = is_binary and is_uniform
            else:
                occ_band_full = b_id_2
                occ_band_stop = b_id_2
                inferred_exact_int = True
        elif ifmax_raw is not None:
            ifmax_arr = np.asarray(ifmax_raw, dtype=np.int64).ravel()
            occ_band_full = int(ifmax_arr.min()) if ifmax_arr.size else b_id_2
            occ_band_stop = int(ifmax_arr.max()) if ifmax_arr.size else b_id_2
            inferred_exact_int = (occ_band_full == occ_band_stop)
        else:
            occ_band_full = b_id_2
            occ_band_stop = b_id_2
            inferred_exact_int = True
        if phys_stop is not None:
            occ_band_stop = max(occ_band_stop, int(phys_stop))
        occupations_are_exact_integer = (
            bool(occ_int_attr) if occ_int_attr is not None else inferred_exact_int
        )
        # b_id_4 is the padded upper bound for the two persistent face-WFN
        # layouts.  Their band axes are sharded over x and y separately, so
        # the canonical divisor is lcm(px, py), NOT the device product.  The
        # transient G-sphere loader uses independently product-padded chunks.
        # Output writers slice back to b_id_4_user (the user's nband).
        # ψ(G) for bands in [b_id_4_user, b_id_4) is forced to zero in
        # load_centroids_band_chunked; energies use a finite sentinel; pair
        # densities / Σ_X / Σ_C therefore see zero contribution from pads.
        # ``nband`` is the LOADED extent = max(chi, sigma); the two optional
        # counts are the per-consumer tops inside it.  Passing neither is the
        # unsplit case and reproduces the pre-2026-08-16 arithmetic exactly.
        nband_chi = int(nband if nband_chi is None else nband_chi)
        nband_sigma = int(nband if nband_sigma is None else nband_sigma)
        if max(nband_chi, nband_sigma) != int(nband):
            raise ValueError(
                f"Meta.from_system: nband={int(nband)} must be "
                f"max(nband_chi={nband_chi}, nband_sigma={nband_sigma}) — it "
                f"is the extent the centroid ψ is LOADED over, so it cannot "
                f"be smaller than either consumer (nothing would be there to "
                f"read) and must not be larger than both (that would load "
                f"bands no consumer sums).  Resolution belongs to "
                f"gw_config.resolve_band_counts; do not re-derive it here.")
        b_id_4_user = int(nband)
        world_size = int(jax.device_count())
        if mesh_xy is None:
            # Compatibility for standalone P=1 constructors and old library
            # callers. Production drivers pass their live mesh so the owner
            # derives the divisor from the actual face specs below.
            band_divisor_or_mesh = world_size
            band_specs = None
        else:
            from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
            band_divisor_or_mesh = mesh_xy
            band_specs = ((PSI_NMU_SPEC, 1), (PSI_MUN_SPEC, 3))
        b_id_4 = padded_axis(
            b_id_4_user, band_divisor_or_mesh,
            name="full loaded-band carrier", specs=band_specs).carrier
        # The LARGER count takes the padded edge (so the default path is
        # byte-for-byte what it was); the smaller takes its literal value.
        b_id_4_chi = b_id_4 if nband_chi >= nband_sigma else nband_chi
        b_id_4_sigma = b_id_4 if nband_sigma >= nband_chi else nband_sigma
        # Both readers handle pad-past-file:
        #   - ``read_Gvecs_to_devices`` (legacy path): pre-zeroed buffer
        #     + capped iteration drop bands past wfn.nbands.
        #   - ``WfnLoader.coeffs_gspace`` (phdf5 path): bulk FFI
        #     read up to the largest world-aligned slice within the
        #     file, then a small replicated tail via h5py + a pure-zero
        #     pad for slots past wfn.nbands.
        # No cap needed here.
        fft_grid = tuple(int(x) for x in wfn.fft_grid)
        cell_volume = float(wfn.cell_volume)
        n_rtot = int(np.prod(fft_grid))
        nspin = int(wfn.nspin)
        nspinor_wfnfile = int(wfn.nspinor)
        nspinor = 4 if bispinor else nspinor_wfnfile
        npol = 4 if nspinor == 4 else 1
        nkx, nky, nkz = (int(x) for x in wfn.kgrid)
        nk_tot = int(sym.nk_tot)
        # The basis owns runtime orbit packing. Without one, use the
        # canonical carrier from the padding owner, including any test pad.
        from runtime.padding import padded_mu_extent
        n_rmu_padded = (int(mu_basis.n_packed) if mu_basis is not None
                        else padded_mu_extent(n_rmu, world_size))
        return cls(
            rank,
            n_proc,
            b_id_0,
            b_id_1,
            b_id_2,
            b_id_3,
            b_id_4,
            fft_grid,
            cell_volume,
            n_rtot,
            n_rmu,
            npol,
            1,
            nspin,
            nspinor,
            nspinor_wfnfile,
            nkx,
            nky,
            nkz,
            nk_tot,
            n_rmu_padded=n_rmu_padded,
            b_id_4_user=b_id_4_user,
            b_id_4_chi=b_id_4_chi,
            b_id_4_sigma=b_id_4_sigma,
            mu_basis=mu_basis,
            occupations_are_exact_integer=occupations_are_exact_integer,
            occ_band_full=occ_band_full,
            occ_band_stop=occ_band_stop,
        )
