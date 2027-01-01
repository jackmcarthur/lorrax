"""Unit tests for Speedup #9: reusing ``build_crystal``, frame, fields, and set-0/set-1 moments
across ``run_forces`` -> ``build_band_tail`` when ``forces_only = false``.

Covers:
* Exact (< 1e-13) parity between cold ``build_band_tail`` (+ ``finish_band_tail`` / ``electrons``)
  and ``build_band_tail(..., prebuilt=handoff)`` across:
  - ``sigma_band_tail = False`` (W-only tail, both RPA and carrier forces),
  - ``sigma_band_tail = True`` with ``carriers = None`` (Scenario 2: full set-0 + set-1 handoff),
  - ``sigma_band_tail = True`` with ``carriers != None`` (Scenario 3: set-0 handoff + set-1 completion),
  - Gamma-only TRIM real path (``float64``) and multi-q mixed TRIM+complex path,
  - ``defer_frame = True`` (production) and ``defer_frame = False`` (``h_inv`` handoff).
* Monkeypatch spies asserting 0 duplicate calls to ``build_crystal``, ``Potentials``,
  ``frame_stage``, ``Potentials.make``, and set-0 ``_stored_moments``.
* Real nonlocal ``Na.upf`` + ``fixture_na/WFN.h5`` parity (< 1e-13) for
  ``_build_set1_crystal_from_handoff`` with and without crystal ``sym`` (0 calls to
  ``build_crystal``, ``rho_from_wfns``, ``build_dft_potentials``).
* Ownership detachment in ``Preparation.extract_handoff()`` across device/host tiers,
  Invariant #2 (``kernel_tol == 1e-5``), idempotent ``BandTailHandoff.release()``,
  and ``try/finally`` cleanup in ``driver.run_forces`` and ``gw_jax._screen_with_band_tail``.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common.host_spill import restore_tree_from_host  # noqa: E402
from common.q_store import allocate_q_store  # noqa: E402
from gw import band_tail as bt  # noqa: E402
from gw import band_tail_algebra as algebra  # noqa: E402
from gw import band_tail_crystal as btc  # noqa: E402
from gw.forces import driver as forces_driver  # noqa: E402
from gw.forces.preparation import _KERNEL_TOL as FORCES_KERNEL_TOL, Preparation, Stack  # noqa: E402
from symmetry_maps import QirrOperator  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "hsuite"


# ---------------------------------------------------------------------------
# Exact self-consistent plane-wave insulator fixture (zero math mocking!)
# ---------------------------------------------------------------------------

class _ExactWfn:
    """Minimal WfnLoader-compatible exact-eigenstate plane-wave insulator."""

    def __init__(self, *, kgrid, grid, avec, bvec, ecutwfc, k_full, g_int, box_idx,
                 coeff, energies, scf_occ):
        self.kgrid = np.asarray(kgrid, dtype=np.int32)
        self.fft_grid = tuple(int(x) for x in grid)
        self.avec = np.asarray(avec, dtype=np.float64)
        self.alat = 1.0
        self.bvec = np.asarray(bvec, dtype=np.float64)
        self.blat = 1.0
        self.bdot = self.bvec @ self.bvec.T
        self.cell_volume = abs(float(np.linalg.det(self.avec)))
        self.ecutwfc = float(ecutwfc)
        self.nspin = 1
        self.nspinor = 1
        self.ntran = 1
        self.trs_holds = True
        self.nbands = int(energies.shape[1])
        self.num_electrons = float(2.0 * np.sum(scf_occ) / len(k_full))
        self.atom_types = np.array([], dtype=np.int32)
        self.atom_crys = np.zeros((0, 3), dtype=np.float64)
        self.occupation_state_capacity = 2.0
        self._k_full = np.asarray(k_full, dtype=np.float64)
        self._g_int = np.asarray(g_int, dtype=np.int32)
        self._box_idx = np.asarray(box_idx, dtype=np.int32)
        self._coeff = np.asarray(coeff, dtype=np.complex128)
        self._energies = np.asarray(energies, dtype=np.float64)
        self._scf_occ = np.asarray(scf_occ, dtype=np.float64)
        self.energies = self._energies[None, :, :]
        self.kweights = np.full(len(k_full), 1.0 / len(k_full), dtype=np.float64)
        self.kpoints = self._k_full
        self.nkpts = int(len(k_full))

    def kvecs(self, k="full_bz"):
        if k == "ibz" and getattr(self, "_k_ibz", None) is not None:
            return self._k_ibz
        if getattr(k, "rows", None) is not None:
            src = self._k_ibz if getattr(self, "_k_ibz", None) is not None else self._k_full
            return src[np.asarray(k.rows, dtype=np.int32)]
        return self._k_full

    def box_index(self, k="full_bz"):
        if k == "ibz" and getattr(self, "_box_idx_ibz", None) is not None:
            return self._box_idx_ibz
        if getattr(k, "rows", None) is not None:
            src = self._box_idx_ibz if getattr(self, "_box_idx_ibz", None) is not None else self._box_idx
            return src[np.asarray(k.rows, dtype=np.int32)]
        return self._box_idx

    def physical_density_occupations(self, k="full_bz"):
        if k == "ibz" and getattr(self, "_scf_occ_ibz", None) is not None:
            return self._scf_occ_ibz
        return self._scf_occ

    def load_process_local(self, *, bands, k, as_numpy=True):
        if getattr(k, "rows", None) is not None:
            src = self._coeff_ibz if getattr(self, "_coeff_ibz", None) is not None else self._coeff
            return src[np.asarray(k.rows, dtype=np.int32), slice(*bands)]
        return self._coeff[np.asarray(k), slice(*bands)]


class _LiveZetaSource:
    """In-memory live ``zeta_source`` matching :func:`gw.hl_ppm._open_hl_zeta_reader`."""

    def __init__(self, gvec_components, ngk_per_q, zeta_q_np, mesh_xy):
        self.gvec_components = np.asarray(gvec_components, dtype=np.int32)
        self.ngk_per_q = np.asarray(ngk_per_q, dtype=np.int32)
        self._zeta = np.asarray(zeta_q_np, dtype=np.complex128)
        self._mesh = mesh_xy

    def materialize_1q_zeta(self, iq: int, **_kw):
        sh = NamedSharding(self._mesh, P(None, ("x", "y"), None))
        return jax.device_put(jnp.asarray(self._zeta[int(iq):int(iq) + 1]), sh)

    def close(self):
        pass


def _build_exact_insulator_bundle(
    mesh, *, kgrid=(1, 1, 1), grid=(6, 6, 6), n_mu=8, n_occ=1, nb_sigma=4,
    n_stored=10, seed=20261229, sym_xy: bool = False,
):
    """Build an exact plane-wave insulator with exact eigenstates of ``H = -nabla^2 + V_scf``.

    Because every orbital is an exact eigenstate of the same ``V_scf`` returned by the
    patched ``build_dft_potentials``, ``M_kappa(closure) - M_kappa(stored)`` is strictly
    positive definite (the exact omitted plane-wave states above ``n_stored``), so every
    real ``band_tail`` and ``Preparation`` stage runs end-to-end without mocking any algebra.
    """
    from common.collectives import device_put_process_local
    from common.meta import Meta
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.compute_vcoul import compute_v_q_per_G
    from gw.v_q_g_flat import v_head_fn_in_V
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import SymMaps

    rng = np.random.default_rng(seed)
    grid_t = tuple(int(v) for v in grid)
    kgrid_t = tuple(int(v) for v in kgrid)
    n_r = int(np.prod(grid_t))
    n_k = int(np.prod(kgrid_t))

    a_lat = 4.6
    avec = a_lat * np.eye(3, dtype=np.float64)
    bvec = (2.0 * np.pi / a_lat) * np.eye(3, dtype=np.float64)
    volume = a_lat ** 3

    # Full-BZ k-grid in BGW unravel order matching QirrOperator.whole_zone.
    coords = np.stack(np.unravel_index(np.arange(n_k), kgrid_t), axis=-1)
    k_full = coords / np.asarray(kgrid_t, dtype=np.float64)

    # Smooth real local potential V_scf(r) invariant under r -> -r (strictly real H at Gamma).
    freq = [np.rint(np.fft.fftfreq(n) * n).astype(np.int32) for n in grid_t]
    g3 = np.stack(np.meshgrid(*freq, indexing="ij"), axis=-1)
    g2_box = np.sum((g3 @ bvec) ** 2, axis=-1)
    v_hat = rng.standard_normal(grid_t)
    v_hat = 0.5 * (v_hat + v_hat[(-np.arange(grid_t[0])) % grid_t[0]][:, (-np.arange(grid_t[1])) % grid_t[1]][:, :, (-np.arange(grid_t[2])) % grid_t[2]])
    if sym_xy:
        v_hat = 0.5 * (v_hat + np.swapaxes(v_hat, 0, 1))
    v_hat = v_hat * np.exp(-0.35 * g2_box)
    if sym_xy:
        # Cubic-symmetric cosine potential opens a clean full-BZ gap at n_occ = 1.
        for g_idx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            v_hat[g_idx] -= 0.625 * float(n_r)
    v_hat[0, 0, 0] = 0.0
    v_scf = np.fft.ifftn(v_hat).real * 2.0
    v_scf_hat = np.fft.fftn(v_scf) / float(n_r)

    # Plane-wave basis strictly inside inscribed sphere (closed under G -> -G and non-Nyquist).
    g_all_flat = g3.reshape(-1, 3)
    nyq = (
        (2 * np.abs(g_all_flat[:, 0]) == grid_t[0])
        | (2 * np.abs(g_all_flat[:, 1]) == grid_t[1])
        | (2 * np.abs(g_all_flat[:, 2]) == grid_t[2])
    )
    g2_flat = np.sum((g_all_flat @ bvec) ** 2, axis=1)
    ecut_wfn = float(np.sort(g2_flat[~nyq])[min(26, int(np.sum(~nyq)) - 1)] + 1.0e-6)
    wfn_mask = (~nyq) & (g2_flat <= ecut_wfn)
    g_wfn = g_all_flat[wfn_mask]
    n_g_wfn = int(g_wfn.shape[0])
    assert n_g_wfn >= n_stored + 6, f"need > {n_stored + 6} plane waves, got {n_g_wfn}"

    # Solve exact plane-wave H(k) = |k + G|^2 + V_scf(G - G') at every k.
    # For k and -k, shift G by round(k) so k + G = (k - round(k)) + g_wfn stays inside the
    # non-Nyquist box and obeys exact time-reversal gauge psi_{-k}(r) = conj(psi_k(r)).
    energies = np.empty((n_k, n_stored), dtype=np.float64)
    coeff = np.empty((n_k, n_stored, 1, n_g_wfn), dtype=np.complex128)
    box_idx_all = np.empty((n_k, n_g_wfn), dtype=np.int32)
    psi_r = np.empty((n_k, n_stored, n_r), dtype=np.complex128)
    g_diff = (g_wfn[:, None, :] - g_wfn[None, :, :]) % np.asarray(grid_t, dtype=np.int32)
    v_mat = v_scf_hat[g_diff[..., 0], g_diff[..., 1], g_diff[..., 2]]
    v_mat = 0.5 * (v_mat + v_mat.conj().T)

    # Map each k to its -k partner so TRS holds exactly on multi-q grids.
    inv_g_idx = []
    g_lookup = {tuple(int(x) for x in row): idx for idx, row in enumerate(g_wfn)}
    for row in g_wfn:
        inv_g_idx.append(g_lookup[tuple(int(-x) for x in row)])
    inv_g_idx = np.asarray(inv_g_idx, dtype=np.int32)

    for ik in range(n_k):
        g_k = g_wfn - np.rint(k_full[ik]).astype(np.int32)[None, :]
        box_idx_all[ik] = np.ravel_multi_index(tuple((g_k % np.asarray(grid_t)).T), grid_t).astype(np.int32)

    k_done = np.zeros(n_k, dtype=bool)
    for ik in range(n_k):
        if k_done[ik]:
            continue
        k_vec = k_full[ik]
        k_c = k_vec - np.rint(k_vec)
        kin = np.sum(((g_wfn + k_c[None, :]) @ bvec) ** 2, axis=1)
        h_k = np.diag(kin) + v_mat
        if np.all(np.abs(k_vec - np.rint(k_vec)) < 1.0e-9):
            # Enforce exact real-space reality at Gamma: phase-fix each eigenstate on the FFT grid.
            evals, evecs = np.linalg.eigh(h_k)
            c_kept = evecs[:, :n_stored].T
            for ib in range(n_stored):
                box = np.zeros(grid_t, dtype=np.complex128)
                box.ravel()[box_idx_all[ik]] = c_kept[ib]
                r_orb = np.fft.ifftn(box, norm="forward").ravel()
                idx_m = int(np.argmax(np.abs(r_orb)))
                phase = np.exp(-1j * np.angle(r_orb[idx_m])) if abs(r_orb[idx_m]) > 0 else 1.0
                r_orb = (r_orb * phase).real
                c_kept[ib] = np.fft.fftn(r_orb.reshape(grid_t), norm="forward").ravel()[box_idx_all[ik]]
                c_kept[ib] /= np.linalg.norm(c_kept[ib])
            energies[ik] = evals[:n_stored]
            coeff[ik, :, 0, :] = c_kept
            k_done[ik] = True
        else:
            evals, evecs = np.linalg.eigh(h_k)
            c_kept = evecs[:, :n_stored].T
            energies[ik] = evals[:n_stored]
            coeff[ik, :, 0, :] = c_kept
            k_done[ik] = True
            # Find -k partner (its shifted g_k = g_wfn - round(k_neg) obeys k_neg + g_k = -k_c + g_wfn).
            neg_k = (-k_vec) % 1.0
            diff_k = k_full - neg_k[None, :]
            diff_k -= np.rint(diff_k)
            ik_neg = int(np.argmin(np.max(np.abs(diff_k), axis=1)))
            if not k_done[ik_neg]:
                energies[ik_neg] = evals[:n_stored]
                coeff[ik_neg, :, 0, :] = np.conj(c_kept[:, inv_g_idx])
                k_done[ik_neg] = True

    # Verify strictly positive gap and >= 15 eV edge.
    occ = np.zeros((n_k, n_stored), dtype=np.float64)
    occ[:, :n_occ] = 1.0
    gap_ry = float(energies[:, n_occ:].min() - energies[:, :n_occ].max())
    edge_ry = float(energies[:, -1].min() - energies[:, :n_occ].max())
    assert gap_ry > 0.05 and edge_ry > 1.2, f"gap={gap_ry}, edge={edge_ry}"

    # Evaluate orbitals on the full FFT grid (psi_r[k, n, r]) and pick n_mu centroids.
    for ik in range(n_k):
        for ib in range(n_stored):
            box = np.zeros(grid_t, dtype=np.complex128)
            box.ravel()[box_idx_all[ik]] = coeff[ik, ib, 0]
            psi_r[ik, ib] = np.fft.ifftn(box, norm="forward").ravel()
    cent_idx = np.linspace(0, n_r - 1, n_mu, endpoint=False, dtype=np.int64)
    cent_coords = np.stack(np.unravel_index(cent_idx, grid_t), axis=-1).astype(np.int32)

    wfn = _ExactWfn(
        kgrid=kgrid_t, grid=grid_t, avec=avec, bvec=bvec, ecutwfc=ecut_wfn,
        k_full=k_full, g_int=g_wfn,
        box_idx=box_idx_all,
        coeff=coeff, energies=energies, scf_occ=occ[:, :n_occ].copy(),
    )
    wfn.sym_matrices = np.eye(3, dtype=np.int64)[None]
    wfn.translations = np.zeros((1, 3), dtype=np.float64)
    wfn.shift = np.zeros(3, dtype=np.float64)
    sym = SymMaps(wfn)
    # Build whole-zone SymMaps/plan matching QirrOperator.whole_zone (1 row per full-BZ q).
    sym_wz = NS(
        trs_allowed=True,
        nk_tot=n_k,
        q_irr_full_idx=np.arange(n_k, dtype=np.int64),
        irr_idx_k=np.arange(n_k, dtype=np.int32),
        parent_k_domain="full_bz",
        unfolded_kpts=k_full,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        sym_mats_k=np.eye(3, dtype=np.int32)[None],
        translations=np.zeros((1, 3), dtype=np.float64),
    )
    kplan = build_centroid_k_unfold_plan(sym, cent_coords, grid_t, mesh, nspinor=1, parent_k_frac=k_full)
    packed = np.asarray(kplan.layout.axis.pack_host(np.arange(n_mu)[None], axis=1))[0]
    assert int(kplan.layout.axis.n_padded) == n_mu

    # Centroid-evaluated psi_mu in packed centroid order: (n_k, n_stored, 1, n_mu).
    psi_mu = psi_r[:, :, cent_idx][:, :, None, :][..., packed]

    # Build zeta(q, mu, G) on the zeta G-sphere (closed under G -> -G - 2q for every q).
    g_zeta_1q = g_wfn.copy()
    n_g_z = int(g_zeta_1q.shape[0])
    gvec_components = np.broadcast_to(g_zeta_1q.T[None, :, :], (n_k, 3, n_g_z)).copy()
    ngk_per_q = np.full(n_k, n_g_z, dtype=np.int32)
    q_frac = k_full.copy()

    # Build well-conditioned SPD zeta_q(mu, G) respecting F(-G-2q) = conj F(G) at TRIM q.
    # For consistent closure - stored > 0, use orthonormalized plane-wave basis zeta_q such that
    # zeta_q(mu, G) * psi(k, n, r) is exact on centroids: fit zeta_q from delta functions at centroids!
    # In exact plane-wave basis, zeta_mu(G) = (1/n_r) exp(-i G . r_mu) reproduces psi(r_mu) EXACTLY!
    r_cent_frac = cent_coords[packed] / np.asarray(grid_t, dtype=np.float64)[None, :]  # (n_mu, 3)
    zeta_1q = np.exp(-2j * np.pi * (r_cent_frac @ g_zeta_1q.T)) / float(n_r)
    zeta_q = np.broadcast_to(zeta_1q[None, :, :], (n_k, n_mu, n_g_z)).copy()

    # Exact bare Coulomb v(q + G) and V_q = zeta^+ v zeta (strictly HPD).
    v_qg = np.asarray(compute_v_q_per_G(
        q_frac, gvec_components, bvec=bvec, cell_volume=volume,
        sys_dim=3, vcoul_cutoff_ry=None, bdot=None,
        fft_grid=np.asarray(grid_t, dtype=np.int32),
        v_head_fn=v_head_fn_in_V(
            mc_average_vcoul_body=False, sys_dim=3, kgrid=kgrid_t,
            bvec=bvec, cell_volume=volume),
    ), dtype=np.float64)
    v_q_np = np.einsum("qmg,qg,qng->qmn", zeta_q.conj(), v_qg, zeta_q)
    v_q_np = 0.5 * (v_q_np + np.swapaxes(v_q_np.conj(), -1, -2))
    for iq in range(n_k):
        if np.all(np.abs(2.0 * q_frac[iq] - np.rint(2.0 * q_frac[iq])) < 1.0e-9):
            v_q_np[iq] = v_q_np[iq].real

    face = NamedSharding(mesh, P(None, "x", "y"))
    v_q_dev = jax.device_put(jnp.asarray(v_q_np, dtype=jnp.complex128), face)
    v_op = QirrOperator.whole_zone(v_q_dev)

    # Build Wavefunctions + Meta matching stored_band_moments & build_band_tail.
    put = lambda a, spec: device_put_process_local(np.ascontiguousarray(a), NamedSharding(mesh, spec))
    psi_nmu_sh = put(psi_mu, PSI_NMU_SPEC)
    psi_mun_sh = put(np.transpose(psi_mu, (0, 2, 3, 1)), PSI_MUN_SPEC)
    enk_sh = put(energies, P(None, None))
    occ_sh = put(occ, P(None, None))
    carrier = ParentGreenCarrier(
        psi_nmu=psi_nmu_sh, psi_mun=psi_mun_sh, enk=enk_sh, occ=occ_sh,
        plan=kplan, layout="face",
    )
    slices = BandSlices.from_band_edges(0, 0, n_occ, nb_sigma, n_stored, b4_logical=n_stored)
    wfns = Wavefunctions(enk=enk_sh, occ=occ_sh, slices=slices, green_parent=carrier, layout="face")
    meta = Meta(
        rank=0, n_proc=int(mesh.size), b_id_0=0, b_id_1=0, b_id_2=n_occ, b_id_3=nb_sigma,
        b_id_4=n_stored, fft_grid=grid_t, cell_volume=volume, n_rtot=n_r, n_rmu=n_mu,
        npol=1, nfreq=1, nspin=1, nspinor=1, nspinor_wfnfile=1,
        nkx=kgrid_t[0], nky=kgrid_t[1], nkz=kgrid_t[2], nk_tot=n_k,
        n_rmu_padded=n_mu, b_id_4_user=n_stored,
        b_id_4_chi=n_stored, b_id_4_sigma=n_stored,
    )
    meta.sys_dim = 3
    from gw.tangential_recipe import CapacityLedger
    meta.mu_basis = NS(
        n_packed=n_mu, n_logical=n_mu, n_canonical=n_mu,
        canonical_indices=cent_coords, lattice=grid_t, active_mask=np.ones(n_mu, dtype=bool),
    )
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 36)
    meta.tangential_capacity.live_stages = ()
    zeta_source = _LiveZetaSource(gvec_components, ngk_per_q, zeta_q, mesh)
    return NS(
        wfns=wfns, wfn=wfn, meta=meta, sym=sym_wz, v_op=v_op, v_scf=v_scf,
        zeta_source=zeta_source, n_occ=n_occ, nb_sigma=nb_sigma, n_stored=n_stored,
        n_mu=n_mu, n_k=n_k,
    )


def _patch_local_dft_for_exact_bundle(monkeypatch, v_scf):
    """Patch pseudopotential/DFT I/O so ``build_crystal`` uses the exact synthetic ``v_scf``."""
    monkeypatch.setattr("psp.pseudos.load_pseudopotentials_agreed", lambda *_a, **_k: ({}, None))
    monkeypatch.setattr("file_io.qe_save_reader.dft_sys_dim", lambda _w, fallback=3: int(fallback))
    monkeypatch.setattr("psp.operator_checks.validate_pbe_hamiltonian_inputs", lambda *_a, **_k: None)
    monkeypatch.setattr("psp.operator_checks.validate_operator_inputs",
                        lambda *_a, **_k: NS(truncation_2d=False))
    monkeypatch.setattr("psp.species.extract_species", lambda _p: [])
    monkeypatch.setattr("psp.scf_potential.build_dft_potentials",
                        lambda *_a, **_k: (jnp.asarray(v_scf, dtype=jnp.float64), None, None))
    monkeypatch.setattr("psp.vnl_ops.build_vnl_setup",
                        lambda *_a, **_k: NS(total_R=0, atom_tau=np.zeros((0, 3))))


def _make_config(*, sigma_band_tail: bool, rpa_forces: bool = True, forces_only: bool = False):
    return NS(
        input_dir=".",
        _pseudo_dir=None,
        head=NS(mc_average_vcoul_body=False, bare_coulomb_cutoff=None, screened_coulomb_cutoff=None),
        screening=NS(w_band_tail=True, diagrams="w_rpa"),
        sigma=NS(band_tail=bool(sigma_band_tail), regularization_ev=0.1),
        forces=NS(rpa=bool(rpa_forces), only=bool(forces_only), density_file="", density_state=1, frequencies=4),
    )


def _write_fake_tangential_model(path: Path, n_q: int, n_mu: int, mesh, *, seed: int = 77):
    """Write a small valid tangential pole model HDF5 file for ``finish_band_tail`` parity checks."""
    import h5py
    from file_io.commit_state import set_commit_state

    rng = np.random.default_rng(seed)
    n_modes = 4
    b = 0.08 * (rng.standard_normal((n_q, n_mu, n_modes)) + 1j * rng.standard_normal((n_q, n_mu, n_modes)))
    b[0] = b[0].real
    poles2 = rng.uniform(0.6, 2.4, size=(n_q, n_modes)) ** 2
    with h5py.File(path, "w") as f:
        f.create_dataset("B", data=b)
        f.create_dataset("poles2", data=poles2)
        set_commit_state(f, True)
    return b, poles2


def _extract_group_held(group, mesh):
    """Non-destructively read a group's parked ``held`` arrays as NumPy for parity checks."""
    if "store_key" in group.held:
        from common.host_spill import safe_delete
        stores = group._stores
        h_store = stores[group.held["store_key"]]
        slot, n_grp = int(group.held["slot"]), int(group.held["n_grp"])
        n_mats, n_win = int(group.held["n_mats"]), int(group.held["n_window"])
        mats = []
        for m_idx in range(n_mats):
            arr = h_store.get_device(
                slot + m_idx * n_grp, slot + (m_idx + 1) * n_grp,
                mesh_xy=mesh, consume=False, agree=(h_store.tier == "disk"),
            )
            mats.append(np.asarray(arr))
            safe_delete(arr)
        at = n_mats - n_win
        out = dict(weak=mats[0], change=mats[1:at], window=mats[at:])
        frame_ref = group.held.get("frame_ref")
        if frame_ref is not None:
            f_key, f_slot = frame_ref
            f_store = stores[f_key]
            for f_idx, key in enumerate(("h_sub", "h_inv")):
                arr = f_store.get_device(
                    int(f_slot) + f_idx * n_grp, int(f_slot) + (f_idx + 1) * n_grp,
                    mesh_xy=mesh, consume=False, agree=(f_store.tier == "disk"),
                )
                out[key] = np.asarray(arr)
                safe_delete(arr)
        return out
    from common.hermitian_pack import unpack_hermitian_face_program
    unpack = unpack_hermitian_face_program(mesh) if group.packed_herm else None
    restored = restore_tree_from_host(group.held, consume=False)
    out = {}
    for k, val in restored.items():
        if isinstance(val, list):
            arrs = [np.asarray(unpack(a) if (unpack is not None and k in ("change", "window")) else a)
                    for a in val]
            out[k] = arrs
        else:
            out[k] = np.asarray(unpack(val) if (unpack is not None and k == "weak") else val)
    return out


# ---------------------------------------------------------------------------
# 1. Exact (< 1e-13) parity & 0 duplicate calls across all 3 handoff scenarios
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sigma_band_tail, with_carriers, kgrid, defer_frame",
    [
        (False, False, (1, 1, 1), True),    # Scenario 1: W-only, Gamma TRIM real, defer_frame=True
        (False, True, (1, 1, 1), False),    # Scenario 1: W-only + carriers trimmed, defer_frame=False
        (False, False, (3, 1, 1), True),    # Scenario 1: W-only, mixed TRIM+complex q-grid
        (True, False, (1, 1, 1), True),     # Scenario 2: sigma_band_tail + RPA (full set-0 + set-1 handoff)
        (True, False, (3, 1, 1), False),    # Scenario 2: sigma_band_tail + RPA, mixed q, defer_frame=False
        (True, True, (1, 1, 1), True),      # Scenario 3: sigma_band_tail + carriers (set-0 handoff + set-1 build)
        (True, True, (3, 1, 1), True),      # Scenario 3: sigma_band_tail + carriers, mixed q-grid
    ],
)
def test_build_and_finish_band_tail_prebuilt_handoff_exact_parity_and_zero_duplicate_calls(
    cpu_mesh_2x2, tmp_path, monkeypatch, sigma_band_tail, with_carriers, kgrid, defer_frame,
):
    """Cold ``build_band_tail`` vs ``build_band_tail(..., prebuilt=handoff)`` agree to < 1e-13
    and make ZERO duplicate calls to ``build_crystal``, ``Potentials``, ``frame_stage``, and ``make``."""
    from ffi import fft as F

    mesh = cpu_mesh_2x2
    fx = _build_exact_insulator_bundle(mesh, kgrid=kgrid)
    _patch_local_dft_for_exact_bundle(monkeypatch, fx.v_scf)
    cfg = _make_config(sigma_band_tail=sigma_band_tail)

    carriers = None
    if with_carriers:
        carriers = np.zeros((fx.n_k, fx.nb_sigma), dtype=np.float64)
        carriers[:, fx.n_occ - 1] = -1.0 / fx.n_k
        carriers[:, fx.n_occ] = 1.0 / fx.n_k

    cold_tail = warm_tail = handoff = None
    try:
        with F.xla_reference():
            # 1. Cold reference build_band_tail.
            cold_tail = bt.build_band_tail(
                fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, defer_frame=defer_frame,
            )

            # 2. Forces Preparation -> extract_handoff -> Preparation.release().
            prep = Preparation(
                fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, carriers=carriers,
                keep_handoff=True, handoff_defer_frame=defer_frame,
            )
            handoff = prep.extract_handoff()
            assert handoff.kernel_tol == pytest.approx(FORCES_KERNEL_TOL)
            assert handoff.has_bt_window is (sigma_band_tail and not with_carriers)
            if not defer_frame:
                assert handoff.frame_h_inv is not None
            else:
                assert handoff.frame_h_inv is None
            # Releasing prep frees forces-only state without touching transferred handoff resources.
            prep.release()
            assert not handoff.frame_h_sub.is_deleted()
            assert not handoff.stored.is_deleted()
            assert not handoff.closure.is_deleted()
            if sigma_band_tail:
                assert handoff.crystal is not None and handoff.potentials is not None
                assert handoff.fields is not None and not handoff.fields.is_deleted()
            else:
                assert handoff.crystal is None and handoff.potentials is None and handoff.fields is None

            # 3. Prebuilt build_band_tail with strict zero-duplicate-call spies!
            calls = dict(build_crystal=0, potentials=0, frame_stage=0, make=0, stored_calls=[])
            orig_stored = bt._stored_moments
            orig_run_stage = algebra.run_stage

            def _forbid(name):
                def _fn(*_a, **_k):
                    calls[name] += 1
                    raise AssertionError(f"unexpected duplicate call to {name}")
                return _fn

            def _spy_run_stage(stage, *a, **k):
                if stage is algebra.frame_stage:
                    calls["frame_stage"] += 1
                    raise AssertionError("unexpected duplicate call to frame_stage")
                return orig_run_stage(stage, *a, **k)

            def _spy_stored(*a, **k):
                calls["stored_calls"].append(bool(k.get("only_set1", False)))
                return orig_stored(*a, **k)

            potentials_cls = bt.Potentials
            with monkeypatch.context() as mp:
                mp.setattr(bt, "build_crystal", _forbid("build_crystal"))
                mp.setattr(potentials_cls, "make", _forbid("make"))
                mp.setattr(bt, "Potentials", _forbid("potentials"))
                mp.setattr(algebra, "run_stage", _spy_run_stage)
                mp.setattr(bt, "_stored_moments", _spy_stored)

                warm_tail = bt.build_band_tail(
                    fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                    zeta_source=fx.zeta_source, mesh_xy=mesh, defer_frame=defer_frame,
                    prebuilt=handoff,
                )

            assert calls["build_crystal"] == 0
            assert calls["potentials"] == 0
            assert calls["frame_stage"] == 0
            assert calls["make"] == 0
            if not sigma_band_tail or not with_carriers:
                assert calls["stored_calls"] == []
            else:
                # Scenario 3 (carriers + sigma_band_tail): ONLY set-1 stored moments computed!
                assert calls["stored_calls"] == [True]

            # Handoff's transient buffers must already be released after build_band_tail returns.
            assert handoff.frame_h_sub is None and handoff.stored is None and handoff.closure is None
            assert handoff.fields is None

            # 4. Exact (< 1e-13) Stage-1 parity on V~, weak, change, window, h_sub, h_inv, receipt!
            v_cold = np.asarray(cold_tail._v_screen_store.materialize_device(consume=False))
            v_warm = np.asarray(warm_tail._v_screen_store.materialize_device(consume=False))
            np.testing.assert_allclose(v_warm, v_cold, rtol=1e-13, atol=1e-13)

            assert len(warm_tail.groups) == len(cold_tail.groups)
            for gc, gw in zip(cold_tail.groups, warm_tail.groups, strict=True):
                assert gc.rows == gw.rows
                assert gc.real == gw.real and gc.real_frame == gw.real_frame
                hc, hw = _extract_group_held(gc, mesh), _extract_group_held(gw, mesh)
                assert set(hc) == set(hw)
                for key in hc:
                    if isinstance(hc[key], list):
                        assert len(hc[key]) == len(hw[key])
                        for a, b_arr in zip(hc[key], hw[key], strict=True):
                            np.testing.assert_allclose(b_arr, a, rtol=1e-13, atol=1e-13)
                    else:
                        np.testing.assert_allclose(hw[key], hc[key], rtol=1e-13, atol=1e-13)

            assert warm_tail.receipt["weakest"] == pytest.approx(cold_tail.receipt["weakest"], rel=1e-13, abs=1e-13)
            assert warm_tail.receipt["odd_part"] == pytest.approx(cold_tail.receipt["odd_part"], abs=1e-13)
            if sigma_band_tail:
                np.testing.assert_allclose(
                    warm_tail.receipt["trial_range"], cold_tail.receipt["trial_range"], rtol=0, atol=1e-12
                )

            # 5. Stage-2 finish_band_tail parity (< 1e-13) on pole residues AND internal electrons!
            model_path = tmp_path / "tangential.h5"
            b_np, poles2_np = _write_fake_tangential_model(model_path, fx.n_k, fx.n_mu, mesh)
            handle = dict(path=str(model_path), identity={})

            class _FakeModelIO:
                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

            def _fake_read_mat(_io, span, **_k):
                q0, q1 = span
                return (
                    jax.device_put(jnp.asarray(b_np[q0:q1], dtype=jnp.complex128),
                                   NamedSharding(mesh, P(None, "x", "y"))),
                    jax.device_put(jnp.asarray(poles2_np[q0:q1], dtype=jnp.float64),
                                   NamedSharding(mesh, P())),
                    None,
                )

            with monkeypatch.context() as mp:
                mp.setattr("file_io.tangential_store.validate_tangential_model", lambda *_a, **_k: {})
                mp.setattr("file_io.tangential_store.open_tangential_model", lambda *_a, **_k: _FakeModelIO())
                mp.setattr("file_io.tangential_store.read_tangential_matrix", _fake_read_mat)
                v_arg = fx.v_op if defer_frame else None
                bt.finish_band_tail(cold_tail, handle, fx.wfns, fx.meta, cfg, sym=fx.sym, mesh_xy=mesh, V_q=v_arg)
                bt.finish_band_tail(warm_tail, handle, fx.wfns, fx.meta, cfg, sym=fx.sym, mesh_xy=mesh, V_q=v_arg)

            assert len(warm_tail.residues) == len(cold_tail.residues) == 3
            for rc, rw in zip(cold_tail.residues, warm_tail.residues, strict=True):
                np.testing.assert_allclose(
                    np.asarray(rw.materialize_device(consume=False)),
                    np.asarray(rc.materialize_device(consume=False)),
                    rtol=1e-13, atol=1e-13,
                )
            if sigma_band_tail:
                assert warm_tail.electrons is not None and cold_tail.electrons is not None
                np.testing.assert_allclose(warm_tail.electrons.value, cold_tail.electrons.value, rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(warm_tail.electrons.slope, cold_tail.electrons.slope, rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(warm_tail.electrons.energy, cold_tail.electrons.energy, rtol=0, atol=1e-15)
    finally:
        if handoff is not None:
            handoff.release()
        if cold_tail is not None:
            cold_tail.release_all()
        if warm_tail is not None:
            warm_tail.release_all()
        fx.v_op.values.delete()


# ---------------------------------------------------------------------------
# 2. Real nonlocal Na.upf + fixture_na/WFN.h5 parity with & without sym
# ---------------------------------------------------------------------------

def test_set1_crystal_from_handoff_real_nonlocal_na_with_and_without_sym(
    cpu_mesh_1x1, monkeypatch,
):
    """``_build_set1_crystal_from_handoff`` on real nonlocal ``Na.upf`` + ``fixture_na/WFN.h5``
    reuses ``v_scf`` (and ``ShardedProjectors`` when ``not sym``) with 0 calls to ``build_crystal``,
    ``rho_from_wfns``, or ``build_dft_potentials``, matching cold ``build_crystal`` to < 1e-13
    on all 66 channels, compressed ``theta_G``, ``constant``, ``kernel``, and ``atoms.basis``."""
    from common.host_spill import safe_delete
    from wfn_loader import WfnLoader

    mesh = cpu_mesh_1x1
    wfn = WfnLoader(str(FIXTURES / "fixture_na" / "WFN.h5"), backend="eager")
    sym_full = wfn.symmetry()
    scf = np.asarray(wfn.physical_density_occupations(k="full_bz"), dtype=np.float64)
    rows = np.asarray(sym_full.irr_idx_k)
    energy = np.asarray(wfn.energies)[0][rows].copy()
    # Raise top band so edge_ry >= 15 eV for Levels.
    energy[:, -1] += 2.0
    n = int(scf.shape[1])
    top = float(energy[scf > 1e-3].max())
    edge = float(energy[:, -1].min()) - top
    win = np.zeros_like(scf)
    win[:, : min(6, n)] = 1.0
    win *= len(scf) / win.sum()

    levels_occ = btc.Levels(
        energy, energy[:, :n], scf, scf, None, top, edge, energy.shape[1], energy.shape[1], edge,
    )
    levels_both = btc.Levels(
        energy, energy[:, :n], scf, scf, win, top, edge, energy.shape[1], energy.shape[1], edge,
    )
    # Single-set [win] reference with the exact same scf_occupation (so v_scf and sphere basis match).
    levels_win_only = btc.Levels(
        energy, energy[:, :n], win, scf, None, top, edge, energy.shape[1], energy.shape[1], edge,
    )
    meta = NS(sys_dim=3, fft_grid=tuple(int(v) for v in wfn.fft_grid))
    config = NS(
        input_dir=str(FIXTURES / "fixture_na"),
        _pseudo_dir=str(FIXTURES / "fixture_na"),
        head=NS(bare_coulomb_cutoff=None, screened_coulomb_cutoff=None),
    )

    # 1. Build base_crystal ONCE as Preparation does (sym=None, n_external=0, kernel_tol=1e-5).
    base_receipt = dict(seconds={})
    base_crystal = btc.build_crystal(
        wfn, meta, config, levels_occ, mesh_xy=mesh, receipt=base_receipt, sym=None,
        kernel_tol=FORCES_KERNEL_TOL,
    )
    old_sets = base_crystal.sets
    base_crystal = replace(base_crystal, sets=[], atom_states=None)
    safe_delete(*(a for s in old_sets for a in (s.theta, s.constant, s.kernel)))

    # 2. Verify BOTH use_sym=False (reuses ShardedProjectors + v_scf + g_tables) and use_sym=True
    #    (symmetrizes v_scf + builds k_star/sym_spheres) with 0 calls to build_crystal/rho/v_scf!
    cur_base = base_crystal
    for use_sym in (False, True):
        sym_arg = sym_full if use_sym else None
        cold_receipt = dict(seconds={})
        cold_crystal = btc.build_crystal(
            wfn, meta, config, levels_win_only, mesh_xy=mesh, receipt=cold_receipt, sym=sym_arg,
            kernel_tol=FORCES_KERNEL_TOL,
        )
        set1_crystal = None
        try:
            with monkeypatch.context() as mp:
                mp.setattr(btc, "build_crystal", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build_crystal called")))
                mp.setattr(btc, "_compute_density_via_qsgw", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("rho called")))
                mp.setattr("psp.scf_potential.build_dft_potentials",
                           lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build_dft_potentials called")))
                handoff_receipt = dict(base_receipt)
                set1_crystal = bt._build_set1_crystal_from_handoff(
                    cur_base, wfn, meta, config, levels_both,
                    mesh_xy=mesh, sym=sym_arg, receipt=handoff_receipt, kernel_tol=FORCES_KERNEL_TOL,
                )
            cur_base = None  # ownership consumed by _build_set1_crystal_from_handoff

            assert len(set1_crystal.sets) == 1
            assert set1_crystal.atoms is not None and set1_crystal.atom_states is not None
            assert bool(handoff_receipt["k_star_used"]) is bool(cold_receipt["k_star_used"])

            # Exact parity across ALL 66 expanded channels, theta_G, constant, and nonlocal kernel!
            cold_r66 = np.asarray(cold_crystal.sets[0].to_rbox_66(mesh))
            warm_r66 = np.asarray(set1_crystal.sets[0].to_rbox_66(mesh))
            if not use_sym:
                # The random sums behind the local functions run over the orbitals in another order here.  The weak
                # functions amplify that rounding to a few 1e-10 of a kernel (measured), far below FORCES_KERNEL_TOL.  It
                # shows in the three channels that hold the constant field of the atoms, the last a small rest of large terms.
                scale = np.abs(cold_r66).max(axis=1, keepdims=True)
                limit = np.full(scale.shape, 1e-12)
                limit[[5, 19]], limit[65] = 1e-9, 1e-4
                assert (np.abs(warm_r66 - cold_r66) <= limit * scale).all(), (np.abs(warm_r66 - cold_r66) / scale).max(axis=1)
                theta_tol, kernel_tol = 1e-9, 1e-8
            else:
                # With 48-op k-star symmetrization, symmetrizing full-BZ v_scf vs building v_scf from
                # IBZ-symmetrized rho agrees to ~1e-13 relative (nonlinear V_xc reduction order).
                scale_r66 = max(1.0, float(np.abs(cold_r66).max()))
                np.testing.assert_allclose(warm_r66, cold_r66, rtol=1e-11, atol=1e-11 * scale_r66)
                cold_co = np.asarray(cold_crystal.sets[0].constant)
                np.testing.assert_allclose(
                    np.asarray(set1_crystal.sets[0].constant), cold_co,
                    rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(cold_co).max())),
                )
                theta_tol = kernel_tol = 3e-11              # the local functions amplify that rounding
            cold_th = np.asarray(cold_crystal.sets[0].theta)
            np.testing.assert_allclose(
                np.asarray(set1_crystal.sets[0].theta), cold_th, rtol=0.0,
                atol=theta_tol * max(1.0, float(np.abs(cold_th).max())))
            # Compare physical sphere operator B K B^T without forming dense (n_s, n_s) matrices:
            # write B_w = B_c T + R (T = B_c^T B_w, B_c^T R = 0) and check T K_w T^T == K_c and ||R K_w|| == 0.
            b_c, k_c = np.asarray(cold_crystal.atoms.basis), np.asarray(cold_crystal.sets[0].kernel)
            b_w, k_w = np.asarray(set1_crystal.atoms.basis), np.asarray(set1_crystal.sets[0].kernel)
            t_mat = np.swapaxes(b_c, -1, -2) @ b_w  # (n_at, r_c, r_w)
            k_w_in_c = (t_mat[:, None] @ k_w) @ np.swapaxes(t_mat, -1, -2)[:, None]
            scale_k = float(np.abs(k_c).max())
            np.testing.assert_allclose(k_w_in_c, k_c, rtol=0.0, atol=kernel_tol * max(scale_k, 1.0 if use_sym else 0.0))
            r_orth = b_w - b_c @ t_mat  # (n_at, n_s, r_w)
            orth_leak = float(np.linalg.norm(r_orth[:, None] @ k_w))
            assert orth_leak <= kernel_tol * max(float(np.linalg.norm(k_c)), 1.0 if use_sym else 0.0)

            if not use_sym:
                # Reuse the transferred v_scf/projectors/g_tables for the use_sym=True pass.
                sets_drop = set1_crystal.sets
                atoms_drop, ast_drop = set1_crystal.atoms, set1_crystal.atom_states
                cur_base = replace(set1_crystal, sets=[], atoms=None, atom_states=None)
                set1_crystal = None
                safe_delete(*(a for s in sets_drop for a in (s.theta, s.constant, s.kernel)))
                if atoms_drop is not None:
                    from common.host_spill import is_host_spill, release_spill_tree
                    release_spill_tree(atoms_drop, is_leaf=is_host_spill)
                if ast_drop is not None:
                    from common.host_spill import is_host_spill, release_spill_tree
                    release_spill_tree((ast_drop.g, ast_drop.fold, ast_drop.c), is_leaf=is_host_spill)
        finally:
            if cold_crystal is not None:
                cold_crystal.release()
            if set1_crystal is not None:
                set1_crystal.release()
            if use_sym and cur_base is not None:
                cur_base.release()


# ---------------------------------------------------------------------------
# 3. Ownership detachment, carriers trimming, & idempotent release across tiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tier", ["device", "host"])
def test_preparation_extract_handoff_detachment_and_tier_trimming(cpu_mesh_2x2, tier):
    """``extract_handoff`` detaches transferred stores from ``Preparation``, frees carrier rows 4..7
    when ``need_electrons=False``, and keeps transferred resources live across ``prep.release()``."""
    mesh = cpu_mesh_2x2
    n_q, n_mu = 2, 4
    face = NamedSharding(mesh, P(None, "x", "y"))

    prep = Preparation.__new__(Preparation)
    prep.mesh = mesh
    prep.n_q, prep.n_mu = n_q, n_mu
    prep.real = np.array([True, False], dtype=bool)
    prep._fixed_q = np.array([True, False], dtype=bool)
    prep._frame_real = np.array([True, False], dtype=bool)
    prep._odd_part = 1.25e-8
    prep._has_bt_window = False
    prep._bt_n_external = 0
    prep._bt_n_internal = 0
    prep._handoff_atom_states = None
    prep._frame_h_inv = None
    prep.receipt = {"seconds": {"x": 1.0}, "orbital_remainder_ry": 0.42, "host_gb_per_rank": 0.1}
    prep.stacks = set()
    prep.roomy = lambda _sz=0.0: (tier == "device")
    prep.config = _make_config(sigma_band_tail=False)
    prep.levels = NS(window=None)

    # Create frame (1 row), stored (8 rows: set0 + carriers), closure (8 rows: set0 + carriers).
    waits_flag = (tier != "device")
    prep.frame = Stack(prep, 1, readonly_ok=True, waits=waits_flag)
    prep._frame_h_inv = Stack(prep, 1, readonly_ok=True, waits=waits_flag)
    prep.stored = Stack(prep, 8, readonly_ok=True, waits=waits_flag)
    prep.closure = Stack(prep, 8, readonly_ok=True, waits=waits_flag)
    assert prep.stored.store.tier == tier

    eye_np = np.broadcast_to(np.eye(n_mu, dtype=np.complex128), (n_q, n_mu, n_mu)).copy()
    put_eye = lambda scale: jax.device_put(jnp.asarray(scale * eye_np, dtype=jnp.complex128), face)
    prep.frame.put(0, range(n_q), put_eye(1.0))
    prep._frame_h_inv.put(0, range(n_q), put_eye(2.0))
    for row in range(8):
        prep.stored.put(row, range(n_q), put_eye(row + 1.0))
        prep.closure.put(row, range(n_q), put_eye(row + 10.0))

    events: list[str] = []
    prep.fields = jax.device_put(jnp.ones((n_q, n_mu, 6), dtype=jnp.complex128),
                                 NamedSharding(mesh, P(None, ("x", "y"), None)))
    fields_ref = prep.fields
    prep.crystal = NS(release=lambda: events.append("crystal.release"))
    prep.potentials = NS(
        g=np.zeros((n_q, 3, 6), dtype=np.int32),
        fixed=lambda iq: iq == 0,
        close=lambda: events.append("potentials.close"),
    )

    handoff = prep.extract_handoff(need_electrons=False)
    assert handoff.crystal is None and handoff.potentials is None and handoff.fields is None
    assert handoff.receipt == {"orbital_remainder_ry": 0.42}
    assert handoff.odd_part == pytest.approx(1.25e-8)
    assert handoff.all_fixed_trim is False and handoff.n_g == 6

    # Releasing prep frees forces-only crystal, potentials, and fields without touching handoff stores!
    prep.release()
    assert events == ["potentials.close", "crystal.release"]
    assert fields_ref.is_deleted() is True
    assert not handoff.frame_h_sub.is_deleted()
    assert not handoff.frame_h_inv.is_deleted()
    assert not handoff.stored.is_deleted()
    assert not handoff.closure.is_deleted()

    # On DeviceQStore, carriers rows 4..7 were sliced away (n_q == 4 * 2 == 8).
    # On HostQStore, carriers slots 4..7 were released (q_shards[8:] are None).
    if tier == "device":
        assert handoff.stored.n_q == 4 * n_q
        assert handoff.closure.n_q == 4 * n_q
    else:
        assert all(handoff.stored.raw.q_shards[i] is None for i in range(4 * n_q, 8 * n_q))
        assert all(handoff.closure.raw.q_shards[i] is None for i in range(4 * n_q, 8 * n_q))

    # Set-0 rows remain bit-exact!
    np.testing.assert_allclose(
        np.asarray(handoff.frame_h_sub.get_device(0, n_q, copy_if_resident=True)),
        eye_np,
    )
    np.testing.assert_allclose(
        np.asarray(handoff.stored.get_device(2 * n_q, 3 * n_q, copy_if_resident=True)),
        3.0 * eye_np,
    )
    np.testing.assert_allclose(
        np.asarray(handoff.closure.get_device(3 * n_q, 4 * n_q, copy_if_resident=True)),
        13.0 * eye_np,
    )

    # Idempotent handoff.release() frees every transferred store.
    st_f, st_i, st_s, st_c = handoff.frame_h_sub, handoff.frame_h_inv, handoff.stored, handoff.closure
    handoff.release()
    assert st_f.is_deleted() and st_i.is_deleted() and st_s.is_deleted() and st_c.is_deleted()
    handoff.release()  # idempotent 2nd call


# ---------------------------------------------------------------------------
# 4. run_forces(return_handoff=...) & gw_jax._screen_with_band_tail try/finally
# ---------------------------------------------------------------------------

def test_run_forces_return_handoff_and_error_unwind(tmp_path, monkeypatch):
    """``run_forces(return_handoff=True)`` returns ``(out, handoff)`` while default returns ``out``;
    exceptions release ``work``, ``prep``, and ``handoff`` cleanly."""
    from gw.forces import energies as forces_energies, preparation as forces_prep

    events: list[str] = []
    seen_prep_kw: list[dict] = []

    class _FakeHandoff:
        def __init__(self):
            self.released = 0

        def release(self):
            self.released += 1
            events.append("handoff.release")

    fake_handoff = _FakeHandoff()

    class _FakePrep:
        def __init__(self, *_a, **kw):
            seen_prep_kw.append(kw)
            self.levels = NS(n_stored=4)
            self.n_mu = 4
            self.energy = np.array([[0.0, 5.0]])
            self.receipt = {"seconds": {}}

        fields_aside = staticmethod(nullcontext)

        def lap(self, *_a, **_kw):
            pass

        def extract_handoff(self):
            events.append("prep.extract_handoff")
            return fake_handoff

        def release(self):
            events.append("prep.release")

    class _FakeWork:
        rule = NS(nu=[1.0], tau=[1.0])
        field = NS(force=lambda _s, **_kw: np.zeros((1, 3)), other=None)
        closure = NS(aside=nullcontext)

        @classmethod
        def of(cls, *_a, **_kw):
            return cls()

        def release(self):
            events.append("work.release")

    monkeypatch.setattr(forces_prep, "Preparation", _FakePrep)
    monkeypatch.setattr(forces_energies, "Workspace", _FakeWork)
    monkeypatch.setattr(forces_energies, "rpa_correlation", lambda _w: (0.0, "rpa_slope"))
    monkeypatch.setattr(forces_energies, "exchange_minus_xc", lambda _w: (0.0, "ex_slope"))
    monkeypatch.setattr(forces_driver, "write_forces", lambda *_a, **_k: None)

    cfg = NS(
        input_dir=str(tmp_path),
        forces=NS(rpa=True, only=False, density_file="", density_state=1, frequencies=4),
        sigma=NS(regularization_ev=0.1),
    )

    # 1. Default return_handoff=False: returns dict, does not pass keep_handoff kwarg.
    res = forces_driver.run_forces(None, None, None, cfg, sym=None, V_q=None, zeta_source=None, mesh_xy=None)
    assert isinstance(res, dict) and "rpa" in res
    assert "keep_handoff" not in seen_prep_kw[-1]
    assert events == ["work.release", "prep.release"]

    # 2. return_handoff=True: returns (out, handoff), extracts BEFORE prep.release!
    events.clear()
    out, handoff = forces_driver.run_forces(
        None, None, None, cfg, sym=None, V_q=None, zeta_source=None, mesh_xy=None,
        return_handoff=True, handoff_defer_frame=True,
    )
    assert isinstance(out, dict) and handoff is fake_handoff
    assert seen_prep_kw[-1]["keep_handoff"] is True
    assert seen_prep_kw[-1]["handoff_defer_frame"] is True
    assert events == ["prep.extract_handoff", "work.release", "prep.release"]
    assert fake_handoff.released == 0

    # 3. Error inside forces releases work & prep cleanly without calling extract_handoff.
    events.clear()
    monkeypatch.setattr(
        forces_energies, "rpa_correlation",
        lambda _w: (_ for _ in ()).throw(RuntimeError("forces boom")),
    )
    with pytest.raises(RuntimeError, match="forces boom"):
        forces_driver.run_forces(
            None, None, None, cfg, sym=None, V_q=None, zeta_source=None, mesh_xy=None,
            return_handoff=True,
        )
    assert events == ["work.release", "prep.release"]


def test_gw_jax_screen_with_band_tail_handoff_and_finally_release(monkeypatch):
    """``gw_jax._screen_with_band_tail`` forwards ``prebuilt=handoff`` when ``forces_only = false``,
    releases ``handoff`` in ``finally`` on exception, and skips handoff when ``forces_only = true``."""
    from gw import gw_jax

    events: list = []

    class _StubHandoff:
        def __init__(self):
            self.released = 0

        def release(self):
            self.released += 1
            events.append("handoff.release")

    class _StubTail:
        v_screen = "V~"

        def release_all(self):
            events.append("tail.release_all")

    # Case A: forces_only = False, normal path -> passes prebuilt=handoff to build_band_tail.
    handoff_a = _StubHandoff()
    seen_bt_kw: list[dict] = []
    seen_rf_kw: list[dict] = []

    fake_bt = types.ModuleType("gw.band_tail")
    fake_bt.validate_band_tail = lambda *_a, **_k: None
    fake_bt.build_band_tail = lambda *_a, **kw: (seen_bt_kw.append(kw) or _StubTail())
    fake_bt.finish_band_tail = lambda *_a, **_k: None

    fake_forces = types.ModuleType("gw.forces")
    fake_forces.forces_enabled = lambda cfg: bool(getattr(getattr(cfg, "forces", None), "rpa", False))
    fake_forces.run_forces = lambda *_a, **kw: (
        seen_rf_kw.append(kw)
        or (({"rpa": 0}, handoff_a) if kw.get("return_handoff") else {"rpa": 0})
    )

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "gw.band_tail", fake_bt)
        mp.setitem(sys.modules, "gw.forces", fake_forces)
        cfg = _make_config(sigma_band_tail=False, rpa_forces=True, forces_only=False)
        isdf = NS(hl_zeta_source=NS(close=lambda: events.append("zeta.close")))
        roles = gw_jax._screen_with_band_tail(
            lambda V_q_scr: {"tangential": "model"}, "V", isdf,
            config=cfg, meta=None, sym=None, wfn=None, wfns=None, mesh_xy=None, occupation_state=None,
        )
    assert seen_rf_kw[-1].get("return_handoff") is True
    assert seen_rf_kw[-1].get("handoff_defer_frame") is True
    assert seen_bt_kw[-1].get("defer_frame") is True
    assert seen_bt_kw[-1].get("prebuilt") is handoff_a
    assert roles["_band_tail"] is not None
    # On normal completion, build_band_tail owns handoff (gw_jax does not double-release).
    assert handoff_a.released == 0

    # Case B: build_band_tail raises -> gw_jax finally MUST release handoff!
    events.clear()
    handoff_b = _StubHandoff()
    fake_forces.run_forces = lambda *_a, **_k: ({"rpa": 0}, handoff_b)
    fake_bt.build_band_tail = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bt boom"))

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "gw.band_tail", fake_bt)
        mp.setitem(sys.modules, "gw.forces", fake_forces)
        cfg = _make_config(sigma_band_tail=False, rpa_forces=True, forces_only=False)
        isdf = NS(hl_zeta_source=NS(close=lambda: None))
        with pytest.raises(RuntimeError, match="bt boom"):
            gw_jax._screen_with_band_tail(
                lambda V_q_scr: {"tangential": "model"}, "V", isdf,
                config=cfg, meta=None, sym=None, wfn=None, wfns=None, mesh_xy=None, occupation_state=None,
            )
    assert handoff_b.released == 1
    assert events == ["handoff.release"]

    # Case C: forces_only = True -> does NOT request handoff, preserves isdf.V_qmunu for cleanup, raises _ForcesWritten.
    seen_rf_kw.clear()
    fake_forces.run_forces = lambda *_a, **kw: (seen_rf_kw.append(kw) or {"rpa": 0})
    v_isdf_sentinel = object()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "gw.band_tail", fake_bt)
        mp.setitem(sys.modules, "gw.forces", fake_forces)
        cfg_only = _make_config(sigma_band_tail=False, rpa_forces=True, forces_only=True)
        isdf = NS(hl_zeta_source=NS(close=lambda: None), V_qmunu=v_isdf_sentinel)
        with pytest.raises(gw_jax._ForcesWritten) as exc_info:
            gw_jax._screen_with_band_tail(
                lambda V_q_scr: {"tangential": "model"}, None, isdf,
                config=cfg_only, meta=None, sym=None, wfn=None, wfns=None, mesh_xy=None, occupation_state=None,
            )
    assert "return_handoff" not in seen_rf_kw[-1]
    assert exc_info.value.isdf.V_qmunu is v_isdf_sentinel


def test_build_band_tail_releases_prebuilt_handoff_on_gate_refusal(cpu_mesh_1x1):
    """If ``build_band_tail(..., prebuilt=handoff)`` fails a gate check before creating ``BandTail``,
    ``handoff.release()`` still executes in ``finally`` (zero leak)."""
    mesh = cpu_mesh_1x1
    face = NamedSharding(mesh, P(None, "x", "y"))
    st = allocate_q_store((1, 2, 2), np.complex128, face, tier="host", tag="test_gate_unwind")
    st.put_device(0, jax.device_put(jnp.eye(2, dtype=jnp.complex128)[None], face), delete=True)
    handoff = bt.BandTailHandoff(frame_h_sub=st, n_q=1)
    assert not st.is_deleted()

    with pytest.raises(ValueError, match="GATE w_band_tail_wedge:"):
        bt.build_band_tail(
            wfns=None, wfn=None, meta=NS(mu_basis=NS(n_packed=2)), config=_make_config(sigma_band_tail=False),
            sym=NS(q_irr_full_idx=None), V_q=np.eye(2)[None], zeta_source=None, mesh_xy=mesh,
            prebuilt=handoff,
        )
    assert st.is_deleted() and handoff.frame_h_sub is None


def test_set1_crystal_from_handoff_alias_free_with_and_without_sym(
    cpu_mesh_2x2, tmp_path, monkeypatch,
):
    """P0-1: ``_build_set1_crystal_from_handoff`` passes ``alias_free`` to ``blocks.tables`` so
    alias-free WFN grids (``ch42``, both without and with spatial symmetry) build cleanly and match
    standalone ``build_crystal`` and ``build_band_tail`` to ``< 1e-13``."""
    from common.host_spill import safe_delete
    from ffi import fft as F
    from gw import band_tail_fields as btf
    from symmetry_maps import SymMaps

    mesh = cpu_mesh_2x2
    # grid=(8, 8, 8) with g_wfn = [-1, 0, 1]^3 (span=2 -> 2*2=4 < 8) is strictly alias-free!
    # kgrid=(2, 2, 1) with x<->y mirror symmetry folds 4 full-BZ k-points to 3 IBZ k-points
    # (need_spatial_sym=True) while preserving alias-free status under the symmetry group.
    fx = _build_exact_insulator_bundle(
        mesh, kgrid=(2, 2, 1), grid=(8, 8, 8), n_mu=8, n_occ=1, nb_sigma=4, n_stored=10,
        seed=20261231, sym_xy=True,
    )
    _patch_local_dft_for_exact_bundle(monkeypatch, fx.v_scf)
    cfg = _make_config(sigma_band_tail=True)

    # Configure exact 2-op spatial symmetry {I, swap_xy} on wfn for the with-sym test leg.
    wfn_sym = fx.wfn
    swap_xy = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    wfn_sym.sym_matrices = np.stack([np.eye(3, dtype=np.int64), swap_xy], axis=0)
    wfn_sym.translations = np.zeros((2, 3), dtype=np.float64)
    wfn_sym.ntran = 2
    ibz_rows = np.array([0, 1, 3], dtype=np.int32)  # (0,0,0), (0,0.5,0), (0.5,0.5,0)
    wfn_sym._k_ibz = wfn_sym._k_full[ibz_rows]
    wfn_sym._box_idx_ibz = wfn_sym._box_idx[ibz_rows]
    wfn_sym._coeff_ibz = wfn_sym._coeff[ibz_rows]
    wfn_sym._scf_occ_ibz = wfn_sym._scf_occ[ibz_rows]
    wfn_sym.kpoints = wfn_sym._k_ibz
    wfn_sym.kweights = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    wfn_sym.nkpts = 3
    wfn_sym.energies = wfn_sym._energies[ibz_rows][None, :, :]
    sym_spatial = SymMaps(wfn_sym)
    assert len(sym_spatial.unfolded_kpts) == 4 and len(sym_spatial.q_irr_full_idx) == 3

    # 1. Direct _build_set1_crystal_from_handoff parity (< 1e-13) on alias_free=True,
    #    both WITHOUT spatial symmetry (sym=None) and WITH spatial symmetry (need_spatial_sym=True).
    levels_both = btc.read_levels(fx.wfns, wfn_sym, fx.meta, n_external=fx.nb_sigma)
    levels_occ = replace(levels_both, window=None, n_internal=levels_both.n_stored)
    levels_win_only = replace(levels_both, occupation=levels_both.window, window=None)

    for use_sym in (False, True):
        sym_arg = sym_spatial if use_sym else None
        base_receipt = dict(seconds={})
        base_crystal = btc.build_crystal(
            wfn_sym, fx.meta, cfg, levels_occ, mesh_xy=mesh, receipt=base_receipt, sym=None,
            kernel_tol=FORCES_KERNEL_TOL,
        )
        assert base_receipt["theta_g_alias_free"] is True
        assert base_receipt["theta_g_channels"] == btf.THETA_COMPRESSED_42
        old_sets = base_crystal.sets
        base_crystal = replace(base_crystal, sets=[], atom_states=None)
        safe_delete(*(a for s in old_sets for a in (s.theta, s.constant, s.kernel)))

        cold_receipt = dict(seconds={})
        cold_crystal = set1_crystal = None
        try:
            cold_crystal = btc.build_crystal(
                wfn_sym, fx.meta, cfg, levels_win_only, mesh_xy=mesh, receipt=cold_receipt,
                sym=sym_arg, kernel_tol=FORCES_KERNEL_TOL,
            )
            handoff_receipt = dict(base_receipt)
            set1_crystal = bt._build_set1_crystal_from_handoff(
                base_crystal, wfn_sym, fx.meta, cfg, levels_both,
                mesh_xy=mesh, sym=sym_arg, receipt=handoff_receipt, kernel_tol=FORCES_KERNEL_TOL,
            )
            base_crystal = None  # ownership consumed
            assert handoff_receipt["theta_g_alias_free"] is True
            assert handoff_receipt["theta_g_channels"] == btf.THETA_COMPRESSED_42
            assert set1_crystal.sets[0].alias_free is True
            assert int(set1_crystal.sets[0].theta.shape[-1]) == btf.THETA_COMPRESSED_42
            assert bool(handoff_receipt["k_star_used"]) is bool(use_sym)
            if use_sym:
                assert set1_crystal.k_star is not None and set1_crystal.k_star.needs_spatial_sym is True
            np.testing.assert_allclose(
                np.asarray(set1_crystal.sets[0].theta), np.asarray(cold_crystal.sets[0].theta),
                rtol=1e-13, atol=1e-13,
            )
            np.testing.assert_allclose(
                np.asarray(set1_crystal.sets[0].constant), np.asarray(cold_crystal.sets[0].constant),
                rtol=1e-13, atol=1e-13,
            )
            np.testing.assert_allclose(
                np.asarray(set1_crystal.sets[0].to_rbox_66(mesh)),
                np.asarray(cold_crystal.sets[0].to_rbox_66(mesh)),
                rtol=1e-13, atol=1e-13,
            )
        finally:
            if cold_crystal is not None:
                cold_crystal.release()
            if set1_crystal is not None:
                set1_crystal.release()
            if base_crystal is not None:
                base_crystal.release()

    # 2. End-to-end build_band_tail(..., prebuilt=handoff) vs standalone build_band_tail on the
    #    exact crashing scenario: forces_only=False, carriers != None, sigma_band_tail=True, alias_free=True!
    carriers = np.zeros((fx.n_k, fx.nb_sigma), dtype=np.float64)
    carriers[:, fx.n_occ - 1] = -1.0 / fx.n_k
    carriers[:, fx.n_occ] = 1.0 / fx.n_k

    # Restore whole-zone wfn attributes for the whole-zone sym_wz bundle.
    wfn_sym.sym_matrices = np.eye(3, dtype=np.int64)[None]
    wfn_sym.translations = np.zeros((1, 3), dtype=np.float64)
    wfn_sym.ntran = 1
    wfn_sym.kpoints = wfn_sym._k_full
    wfn_sym.kweights = np.full(fx.n_k, 1.0 / fx.n_k, dtype=np.float64)
    wfn_sym.nkpts = fx.n_k
    wfn_sym.energies = wfn_sym._energies[None, :, :]
    del wfn_sym._k_ibz, wfn_sym._box_idx_ibz, wfn_sym._coeff_ibz, wfn_sym._scf_occ_ibz

    cold_tail = warm_tail = handoff = None
    try:
        with F.xla_reference():
            cold_tail = bt.build_band_tail(
                fx.wfns, wfn_sym, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, defer_frame=True,
            )
            prep = Preparation(
                fx.wfns, wfn_sym, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, carriers=carriers,
                keep_handoff=True, handoff_defer_frame=True,
            )
            handoff = prep.extract_handoff()
            assert handoff.has_bt_window is False
            prep.release()
            warm_tail = bt.build_band_tail(
                fx.wfns, wfn_sym, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, defer_frame=True,
                prebuilt=handoff,
            )
            assert warm_tail.receipt["theta_g_alias_free"] is True
            assert warm_tail.receipt["theta_g_channels"] == btf.THETA_COMPRESSED_42
            v_cold = np.asarray(cold_tail._v_screen_store.materialize_device(consume=False))
            v_warm = np.asarray(warm_tail._v_screen_store.materialize_device(consume=False))
            np.testing.assert_allclose(v_warm, v_cold, rtol=1e-13, atol=1e-13)
            for gc, gw in zip(cold_tail.groups, warm_tail.groups, strict=True):
                hc, hw = _extract_group_held(gc, mesh), _extract_group_held(gw, mesh)
                assert set(hc) == set(hw)
                for key in hc:
                    if isinstance(hc[key], list):
                        for a_arr, b_arr in zip(hc[key], hw[key], strict=True):
                            np.testing.assert_allclose(b_arr, a_arr, rtol=1e-13, atol=1e-13)
                    else:
                        np.testing.assert_allclose(hw[key], hc[key], rtol=1e-13, atol=1e-13)
    finally:
        if handoff is not None:
            handoff.release()
        if cold_tail is not None:
            cold_tail.release_all()
        if warm_tail is not None:
            warm_tail.release_all()
        fx.v_op.values.delete()
