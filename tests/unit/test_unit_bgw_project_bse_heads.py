"""End-to-end CPU unit tests for BerkeleyGW ``eps0mat.h5``/``epsmat.h5`` projection
with LORRAX BSE (coarse AND fine-grid ``kgrid_fine`` ``srlr``) and GW head pathways.

Covers all four projection pathways on a 2x2 emulated CPU mesh:
1. Pathway A — 3D bulk semiconductor (``sys_dim = 3``, ``icutv = 0``) starting from an
   ``hf`` producer with NO prior ``W0_qmunu``, ``vhead``, ``whead``, ``S_cart_head``,
   ``head_wing_L/R``, or ``W0_lr``: verifies wing unfolding of the O(1) 3D Gamma
   head-wing body term, ``vhead``/``whead``/``S_cart_head``/``head_wing_L/R``/
   ``S_cart_head_direct`` identities, exact Woodbury ``W0_lr``, coarse BSE
   ``load_bse_data_from_restart_sharded`` & exact TDA BSE eigenvalue parity, and
   3D ``kgrid_fine`` ``srlr`` compatibility.
2. Pathway B — 2D slab (``sys_dim = 2``, ``icutv = 6``) for BOTH standard non-subsampled
   ``eps0mat.h5`` (fitted ``alpha_2D`` / ``S_cart_head`` matching ``vcoul.Slab2D``)
   AND NNS ``subsampled`` ``eps0mat.h5`` (both embedded ``subweights`` and sibling
   ``subweights.dat``): verifies ``whead``, ``S_cart_head``, 2D ``2*n_z + 1``
   ``W0_lr`` channels, coarse BSE loading, AND full 2D ``kgrid_fine`` ``srlr``
   (``build_w_head_channel``, ``_srlr_terms``, ``densify_w_srlr``).
3. Pathway C — 3D metal (``sys_dim = 3``, ``icutv = 0``): literal ``q0 = (0, 0, 0)``
   preserves the finite metallic ``G = 0`` head & wings directly inside
   ``W0_qmunu[Gamma]`` (``drop_head = False``, ``whead = 0``, ``metal_head_embedded``),
   while nonzero ``q0`` metallic files use Thomas-Fermi ``static_kappa2`` via
   ``vcoul.Bulk3D``.
4. Pathway D — Static ``omega = 0`` extraction from ``freq_dep = 1`` (HL-PPM) and
   ``freq_dep = 2`` (full-frequency, verifying higher frequency slots are ignored),
   plus ``GATE`` refusals for invalid frequency-0 or ``head_mode``.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _cpu_mesh() -> Mesh:
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs 4 host CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(cpu[:4]).reshape(2, 2), ("x", "y"))


def _full_q_grid(kgrid: tuple[int, int, int]) -> np.ndarray:
    """Uniform unshifted q grid in BGW/LORRAX crystal coordinates matching ``SymMaps``."""
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import bgw_integer_q_to_fractional

    ints = np.array(list(itertools.product(*[range(n) for n in kgrid])), dtype=np.int64)
    return np.asarray(bgw_integer_q_to_fractional(ints, np.asarray(kgrid)), dtype=np.float64)


def _write_synthetic_wfn(
    path: Path,
    *,
    bvec: np.ndarray,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    ecutwfc: float,
    ecutrho: float,
    rho_components: np.ndarray,
    n_bands: int = 4,
    n_occ: int = 2,
    metallic: bool = False,
    enk_ry: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Write a minimal valid complex-flavor BGW WFN.h5 readable by WfnLoader."""
    bvec = np.asarray(bvec, dtype=np.float64)
    avec = np.linalg.inv(bvec).T * (2.0 * np.pi)
    cell_volume = float(abs(np.linalg.det(avec)))
    recvol = float(abs(np.linalg.det(bvec)))
    adot = avec @ avec.T
    bdot = bvec @ bvec.T

    q_full = _full_q_grid(kgrid)
    nk = int(q_full.shape[0])
    ng_rho = int(rho_components.shape[0])
    ngk_val = min(4, ng_rho)
    ngk = np.full(nk, ngk_val, dtype=np.int32)

    # Store 2 spare non-degenerate bands above n_bands in WFN.h5 so GW/BSE
    # multiplet-closure checks certify the upper edge of number_bands_chi = n_bands.
    n_bands_wfn = int(n_bands) + 2
    if enk_ry is None:
        base = np.linspace(-0.8, 1.8, n_bands_wfn)
        if not metallic:
            base[n_occ:] += 0.35
        enk_wfn = np.tile(base[None, :], (nk, 1))
        for ik in range(nk):
            enk_wfn[ik] += 0.02 * np.cos(2.0 * np.pi * np.sum(q_full[ik]))
        enk_ry = enk_wfn[:, :n_bands].copy()
    else:
        extra = enk_ry[:, -1:] + np.array([[0.3, 0.6]], dtype=np.float64)
        enk_wfn = np.concatenate([enk_ry, extra], axis=1)
    el = enk_wfn[None, :, :]  # (1, nk, n_bands_wfn)

    if metallic:
        ifmax = np.full((1, nk), n_occ, dtype=np.int32)
        if nk > 1:
            ifmax[0, 1] = max(1, n_occ - 1)
        occ = np.zeros((1, nk, n_bands_wfn), dtype=np.float64)
        for ik in range(nk):
            occ[0, ik, : int(ifmax[0, ik])] = 1.0
        occ[0, 0, n_occ - 1] = 0.5
        occ[0, 0, n_occ] = 0.5
    else:
        ifmax = np.full((1, nk), n_occ, dtype=np.int32)
        occ = np.zeros((1, nk, n_bands_wfn), dtype=np.float64)
        occ[0, :, :n_occ] = 1.0

    fields = {
        "versionnumber": np.int32(1),
        "flavor": np.int32(2),
        "kpoints/nspin": np.int32(1),
        "kpoints/nspinor": np.int32(1),
        "kpoints/nrk": np.int32(nk),
        "kpoints/mnband": np.int32(n_bands_wfn),
        "kpoints/ngkmax": np.int32(ngk_val),
        "kpoints/ecutwfc": np.float64(ecutwfc),
        "kpoints/kgrid": np.asarray(kgrid, dtype=np.int32),
        "kpoints/shift": np.zeros(3, dtype=np.float64),
        "kpoints/ngk": ngk,
        "kpoints/ifmin": np.ones((1, nk), dtype=np.int32),
        "kpoints/ifmax": ifmax,
        "kpoints/w": np.full(nk, 1.0 / nk, dtype=np.float64),
        "kpoints/rk": q_full,
        "kpoints/el": el,
        "kpoints/occ": occ,
        "gspace/ng": np.int32(ng_rho),
        "gspace/ecutrho": np.float64(ecutrho),
        "gspace/FFTgrid": np.asarray(fft_grid, dtype=np.int32),
        "gspace/components": np.asarray(rho_components, dtype=np.int32),
        "symmetry/ntran": np.int32(1),
        "symmetry/cell_symmetry": np.int32(0),
        "symmetry/mtrx": np.eye(3, dtype=np.int32)[None],
        "symmetry/tnp": np.zeros((1, 3), dtype=np.float64),
        "crystal/celvol": np.float64(cell_volume),
        "crystal/recvol": np.float64(recvol),
        "crystal/alat": np.float64(1.0),
        "crystal/blat": np.float64(1.0),
        "crystal/nat": np.int32(1),
        "crystal/avec": avec,
        "crystal/bvec": bvec,
        "crystal/adot": adot,
        "crystal/bdot": bdot,
        "crystal/atyp": np.asarray([1], dtype=np.int32),
        "crystal/apos": np.zeros((1, 3), dtype=np.float64),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for key, val in fields.items():
            f.create_dataset("mf_header/" + key, data=val)
        gvecs_wfn = np.tile(rho_components[:ngk_val], (nk, 1)).astype(np.int32)
        f.create_dataset("wfns/gvecs", data=gvecs_wfn)
        coeffs = np.zeros((n_bands_wfn, 1, int(np.sum(ngk)), 2), dtype=np.float64)
        for ib in range(n_bands_wfn):
            for ik in range(nk):
                coeffs[ib, 0, ik * ngk_val + (ib % ngk_val), 0] = 1.0
        f.create_dataset("wfns/coeffs", data=coeffs)
    return q_full, enk_ry


def _write_synthetic_zeta(
    path: Path,
    *,
    wfn_path: Path,
    zeta_np: np.ndarray,
    gvec_np: np.ndarray,
    ngk_np: np.ndarray,
    r_mu_fft_idx: np.ndarray,
    fft_grid: tuple[int, int, int],
    ecut_zeta: float,
) -> None:
    """Write a committed G-flat ``zeta_q.h5`` readable by ``ZetaLoader``."""
    from file_io.commit_state import set_commit_state
    from file_io.isdf_header import IsdfHeader, write_isdf_header

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(wfn_path, "r") as fw, h5py.File(path, "w") as f:
        fw.copy("mf_header", f)
        f.create_dataset("zeta_q_G", data=np.asarray(zeta_np, dtype=np.complex128))
    write_isdf_header(
        path,
        IsdfHeader(
            density="scalar",
            vertex_mu_L=0,
            r_mu_fft_idx=np.asarray(r_mu_fft_idx, dtype=np.int64),
            r_mu_crystal=np.asarray(r_mu_fft_idx, dtype=np.float64) / np.asarray(fft_grid, dtype=np.float64),
            zeta_layout="G_flat",
            gvec_components=np.asarray(gvec_np, dtype=np.int32),
            ngk_per_q=np.asarray(ngk_np, dtype=np.int32),
            zeta_cutoff_ry=float(ecut_zeta),
        ),
    )
    with h5py.File(path, "a") as f:
        set_commit_state(f, True)


def _write_synthetic_bundle(
    path: Path,
    *,
    mesh: Mesh,
    V_q: np.ndarray,
    G0: np.ndarray,
    psi_parent_y: np.ndarray,
    enk_full: np.ndarray,
    kgrid: tuple[int, int, int],
    n_occ: int,
    sys_dim: int,
    bare_coulomb_cutoff: float,
    r_mu_fft_idx: np.ndarray,
    fft_grid: tuple[int, int, int],
    W0_q: np.ndarray | None = None,
    vhead: complex | None = None,
    whead: np.ndarray | None = None,
    S_cart_head: np.ndarray | None = None,
    compute_mode: str = "hf",
) -> None:
    """Write a committed canonical ``tmp/interactions.h5`` bundle (HF or GW)."""
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import RESTART_FORMAT_VERSION
    W_SERIES_ATTR = "screening_diagrams"
    from file_io.tagged_arrays import (
        BAND_WINDOW_CARRIER_DATASET,
        BAND_WINDOW_SCHEMA_DATASET,
        BAND_WINDOW_SCHEMA_VERSION,
        COULOMB_POLICY_DATASET,
        ZETA_FIT_WINDOWS_DATASET,
        _shape_receipt_attrs,
        format_coulomb_policy,
    )
    from file_io.wfn_basis import centroid_table_md5
    from runtime.padding import padded_axis, padded_mu_axis

    nq, n_mu, _ = V_q.shape
    nk, nb, ns, _ = psi_parent_y.shape
    div = int(mesh.devices.size)
    mu_tag = padded_mu_axis(n_mu, div)
    band_tag = padded_axis(nb, div, name="band_tag")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Write matching interp_points.dat in the GW run directory using canonical write_centroid_file.
    cent_path = path.parent.parent / "interp_points.dat"
    if not cent_path.exists():
        from file_io.centroids import write_centroid_file
        write_centroid_file(
            str(cent_path),
            np.asarray(r_mu_fft_idx, dtype=np.int64),
            fft_grid,
            fft_grid,
            header="synthetic test centroids",
        )
    cpolicy = format_coulomb_policy(
        {
            "sys_dim": str(int(sys_dim)),
            "mc_average_vcoul_body": "false",
            "use_bgw_vcoul": "false",
            "mc_average_placement": "off",
            "bare_coulomb_cutoff": str(float(bare_coulomb_cutoff)),
        }
    )
    with h5py.File(path, "w") as f:
        set_commit_state(f, False)
        f.create_dataset("restart_format_version", data=np.int64(RESTART_FORMAT_VERSION))
        f.create_dataset("psi_parent_k_rows", data=np.arange(nk, dtype=np.int64))
        f.create_dataset("kgrid", data=np.asarray(kgrid, dtype=np.int64))
        f.create_dataset("n_rmu_logical", data=np.int64(n_mu))
        f.create_dataset(BAND_WINDOW_SCHEMA_DATASET, data=np.int64(BAND_WINDOW_SCHEMA_VERSION))
        f.create_dataset("band_window", data=np.asarray([0, 0, n_occ, nb, nb], dtype=np.int64))
        f.create_dataset(
            BAND_WINDOW_CARRIER_DATASET,
            data=np.asarray([0, 0, n_occ, nb, band_tag.carrier], dtype=np.int64),
        )
        f.create_dataset("band_window_split", data=np.asarray([nb, nb], dtype=np.int64))
        f.create_dataset(ZETA_FIT_WINDOWS_DATASET, data=np.asarray([0, nb, 0, nb], dtype=np.int64))
        f.create_dataset(COULOMB_POLICY_DATASET, data=np.asarray(cpolicy.encode("utf-8"), dtype="S"))
        f.attrs["centroids_charge_md5"] = centroid_table_md5(r_mu_fft_idx, fft_grid, fft_grid)
        f.attrs["gw_compute_mode"] = str(compute_mode)
        if W0_q is not None:
            f.attrs["gw_screening_diagrams"] = "w_rpa"

        ds_v = f.create_dataset("V_qmunu", data=np.asarray(V_q, dtype=np.complex128))
        for ak, av in _shape_receipt_attrs(
            (nq, mu_tag.carrier, mu_tag.carrier),
            (nq, n_mu, n_mu),
            axis_receipts=[(1, mu_tag), (2, mu_tag)],
        ).items():
            ds_v.attrs[ak] = av
        ds_v.attrs["V_ready"] = True

        if W0_q is not None:
            ds_w = f.create_dataset("W0_qmunu", data=np.asarray(W0_q, dtype=np.complex128))
            for ak, av in _shape_receipt_attrs(
                (nq, mu_tag.carrier, mu_tag.carrier),
                (nq, n_mu, n_mu),
                axis_receipts=[(1, mu_tag), (2, mu_tag)],
            ).items():
                ds_w.attrs[ak] = av
            ds_w.attrs["W0_ready"] = True
            ds_w.attrs[W_SERIES_ATTR] = "w_rpa"

        ds_psi = f.create_dataset("psi_parent_y", data=np.asarray(psi_parent_y, dtype=np.complex128))
        for ak, av in _shape_receipt_attrs(
            (nk, band_tag.carrier, ns, mu_tag.carrier),
            (nk, nb, ns, n_mu),
            axis_receipts=[(1, band_tag), (3, mu_tag)],
        ).items():
            ds_psi.attrs[ak] = av
        ds_psi.attrs["psi_layout"] = "face"

        ds_e = f.create_dataset("enk_full", data=np.asarray(enk_full, dtype=np.float64))
        for ak, av in _shape_receipt_attrs(
            (nk, band_tag.carrier),
            (nk, nb),
            axis_receipts=[(1, band_tag)],
        ).items():
            ds_e.attrs[ak] = av

        ds_g0 = f.create_dataset("G0_mu_nu", data=np.asarray(G0, dtype=np.complex128))
        for ak, av in _shape_receipt_attrs(
            (mu_tag.carrier,),
            (n_mu,),
            axis_receipts=[(0, mu_tag)],
        ).items():
            ds_g0.attrs[ak] = av

        if vhead is not None:
            f.create_dataset("vhead", data=np.complex128(vhead))
        if whead is not None:
            ds_wh = f.create_dataset("whead", data=np.asarray(whead, dtype=np.complex128).reshape(-1))
            ds_wh.attrs["omega_grid"] = np.zeros(ds_wh.shape[0], dtype=np.float64)
            ds_wh.attrs[W_SERIES_ATTR] = "w_rpa"
        if S_cart_head is not None:
            f.create_dataset("S_cart_head", data=np.asarray(S_cart_head, dtype=np.complex128))

        set_commit_state(f, True)


def _write_bgw_eps_pair(
    bgw_dir: Path,
    *,
    wfn_path: Path,
    rho_components: np.ndarray,
    bdot: np.ndarray,
    kgrid: tuple[int, int, int],
    icutv: int,
    ecuts: float,
    q0_list: np.ndarray,
    eps0_mats: list[np.ndarray],
    q_nonzero: np.ndarray,
    eps_mats: list[np.ndarray],
    freq_dep: int = 0,
    freqs_ev: np.ndarray | None = None,
    subsample: int = 0,
    subweights: np.ndarray | None = None,
    intraband_flag: int = 0,
    write_subweights_dat: bool = False,
) -> None:
    """Write BerkeleyGW ``eps0mat.h5`` and (if nonzero q exist) ``epsmat.h5``."""
    from file_io import bgw_epsmat as be

    bgw_dir.mkdir(parents=True, exist_ok=True)
    if freqs_ev is None:
        freqs_ev = np.zeros((1, 2), dtype=np.float64)
    freqs_ev = np.asarray(freqs_ev, dtype=np.float64)
    nfreq = int(freqs_ev.shape[0])

    # eps0mat.h5
    qg0 = [be.q_gspace(rho_components, bdot, q0_list[i], ecuts, is_q0=True) for i in range(len(q0_list))]
    nmtx0 = [int(qg.nmtx) for qg in qg0]
    eps0_path = bgw_dir / "eps0mat.h5"
    be.create_epsmat_file(
        str(eps0_path),
        wfn_file=str(wfn_path),
        qpts=q0_list,
        qgrid=kgrid,
        nmtx=nmtx0,
        ecuts=ecuts,
        nband=4,
        efermi_ry=0.0,
        icutv=icutv,
        freq_dep=freq_dep,
        freqs_ev=freqs_ev,
        subsample=subsample,
        subweights=None if write_subweights_dat else subweights,
        intraband_flag=intraband_flag,
    )
    be.write_q_gspaces(
        str(eps0_path),
        [(iq, qg0[iq], np.zeros(qg0[iq].nmtx, dtype=np.float64)) for iq in range(len(qg0))],
    )
    with h5py.File(eps0_path, "a") as f:
        for iq, mat_f in enumerate(eps0_mats):
            # mat_f has shape (nfreq, n, n) in physical epsinv(G, G') orientation;
            # BGW file layout stores [a, b] = epsinv(G_b, G_a) = transpose!
            n = int(qg0[iq].nmtx)
            for ifreq in range(nfreq):
                T = np.asarray(mat_f[ifreq], dtype=np.complex128).T
                f[be.MATRIX][iq, 0, ifreq, :n, :n, 0] = T.real
                f[be.MATRIX][iq, 0, ifreq, :n, :n, 1] = T.imag
    be.write_q_diagonals(
        str(eps0_path),
        [(iq, np.diag(eps0_mats[iq][0])) for iq in range(len(eps0_mats))],
    )

    if write_subweights_dat and subweights is not None:
        lines = [f" {len(subweights)}"]
        lines.extend(f" {float(w):.16e}" for w in np.asarray(subweights, dtype=np.float64))
        (bgw_dir / "subweights.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # epsmat.h5 (if nonzero q exist)
    if len(q_nonzero) > 0:
        qgn = [be.q_gspace(rho_components, bdot, q_nonzero[i], ecuts, is_q0=False) for i in range(len(q_nonzero))]
        nmtxn = [int(qg.nmtx) for qg in qgn]
        eps_path = bgw_dir / "epsmat.h5"
        be.create_epsmat_file(
            str(eps_path),
            wfn_file=str(wfn_path),
            qpts=q_nonzero,
            qgrid=kgrid,
            nmtx=nmtxn,
            ecuts=ecuts,
            nband=4,
            efermi_ry=0.0,
            icutv=icutv,
            freq_dep=freq_dep,
            freqs_ev=freqs_ev,
            intraband_flag=intraband_flag,
        )
        be.write_q_gspaces(
            str(eps_path),
            [(iq, qgn[iq], np.zeros(qgn[iq].nmtx, dtype=np.float64)) for iq in range(len(qgn))],
        )
        with h5py.File(eps_path, "a") as f:
            for iq, mat_f in enumerate(eps_mats):
                n = int(qgn[iq].nmtx)
                for ifreq in range(nfreq):
                    T = np.asarray(mat_f[ifreq], dtype=np.complex128).T
                    f[be.MATRIX][iq, 0, ifreq, :n, :n, 0] = T.real
                    f[be.MATRIX][iq, 0, ifreq, :n, :n, 1] = T.imag
        be.write_q_diagonals(
            str(eps_path),
            [(iq, np.diag(eps_mats[iq][0])) for iq in range(len(eps_mats))],
        )


def _vcoul_single(
    *,
    gvecs: np.ndarray,
    qpt: np.ndarray,
    bvec: np.ndarray,
    cell_volume: float,
    sys_dim: int,
) -> np.ndarray:
    """Evaluate LORRAX ``v(q+G)/Omega`` (Ry) for one q-point and ``(n_g, 3)`` Miller indices."""
    from gw.compute_vcoul import compute_v_q_per_G

    g = np.asarray(gvecs, dtype=np.int32)
    q = np.asarray(qpt, dtype=np.float64)[None, :]
    out = compute_v_q_per_G(
        q,
        g.T[None, :, :],
        bvec=np.asarray(bvec, dtype=np.float64),
        cell_volume=float(cell_volume),
        sys_dim=int(sys_dim),
    )
    return np.asarray(out[0], dtype=np.float64)


def _make_epsmat_cfg(
    tmp_path: Path,
    *,
    source_restart: Path,
    parent_input_file: Path,
    output_dir: Path,
    bgw_reference: Path,
    head_mode: str = "auto",
    name: str = "epsmat.in",
):
    """Write a real ``[epsmat]`` input file and load it via ``EpsmatConfig.from_input_file``."""
    from gw.epsmat_config import EpsmatConfig

    deck = tmp_path / name
    deck.write_text(
        "[epsmat]\n"
        "mode = project\n"
        f"source_restart = {source_restart}\n"
        f"parent_input_file = {parent_input_file}\n"
        f"output_dir = {output_dir}\n"
        f"bgw_reference = {bgw_reference}\n"
        f"head_mode = {head_mode}\n",
        encoding="utf-8",
    )
    return EpsmatConfig.from_input_file(str(deck))


def _build_rpa_system(
    *,
    bvec: np.ndarray,
    kgrid: tuple[int, int, int],
    sys_dim: int,
    ecut_zeta: float,
    ecut_rho: float,
    n_mu: int = 8,
    n_bands: int = 4,
    n_occ: int = 2,
    seed: int = 42,
):
    """Construct a self-consistent synthetic crystal, zeta_q, V_q, chi0_q, W_q, and psi."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import CoulombGeometry

    rng = np.random.default_rng(seed)
    bvec = np.asarray(bvec, dtype=np.float64)
    avec = np.linalg.inv(bvec).T * (2.0 * np.pi)
    cell_volume = float(abs(np.linalg.det(avec)))
    bdot = bvec @ bvec.T
    q_full = _full_q_grid(kgrid)
    nq = int(q_full.shape[0])

    # Build Miller grid covering ecut_rho
    max_n = [int(np.ceil(np.sqrt(ecut_rho) / np.linalg.norm(bvec[i]))) + 1 for i in range(3)]
    ranges = [np.arange(-m, m + 1, dtype=np.int32) for m in max_n]
    gx, gy, gz = np.meshgrid(*ranges, indexing="ij")
    all_m = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    k2_rho = np.sum((all_m @ bvec) ** 2, axis=1)
    keep_rho = all_m[k2_rho <= ecut_rho + 1e-12]
    # Sort so G=(0,0,0) is index 0
    order_rho = np.lexsort((keep_rho[:, 2], keep_rho[:, 1], keep_rho[:, 0], np.sum((keep_rho @ bvec) ** 2, axis=1)))
    rho_components = np.ascontiguousarray(keep_rho[order_rho], dtype=np.int32)
    assert np.all(rho_components[0] == 0)

    # Centroids on a clean FFT grid (large enough that no sphere G reaches the FFT box corner)
    fft_grid = (12, 12, 16 if sys_dim == 2 else 12)
    r_mu_fft_idx = np.array(
        [np.unravel_index((i * 37 + 11) % int(np.prod(fft_grid)), fft_grid) for i in range(n_mu)],
        dtype=np.int64,
    )
    r_mu_cart = (r_mu_fft_idx / np.asarray(fft_grid, dtype=np.float64)) @ avec

    geom = CoulombGeometry(bvec=bvec, cell_volume=cell_volume)
    spheres = []
    ngk_list = []
    for iq in range(nq):
        q = q_full[iq]
        k2 = np.sum(((q[None, :] + rho_components) @ bvec) ** 2, axis=1)
        sp = rho_components[k2 <= ecut_zeta + 1e-12]
        # Keep G=(0,0,0) first at Gamma
        ord_q = np.argsort(np.sum(((q[None, :] + sp) @ bvec) ** 2, axis=1), kind="stable")
        sp = sp[ord_q]
        spheres.append(sp)
        ngk_list.append(int(sp.shape[0]))
    ngk_max = max(ngk_list)
    from common.gvec_fft_box import fft_box_pad_sentinel
    sentinel, _ = fft_box_pad_sentinel(fft_grid)
    gvec_np = np.broadcast_to(
        np.asarray(sentinel, dtype=np.int32)[None, :, None], (nq, 3, ngk_max)
    ).copy()
    ngk_np = np.asarray(ngk_list, dtype=np.int32)
    zeta_np = np.zeros((nq, n_mu, ngk_max), dtype=np.complex128)

    V_q = np.zeros((nq, n_mu, n_mu), dtype=np.complex128)
    chi0_q = np.zeros((nq, n_mu, n_mu), dtype=np.complex128)
    W_q = np.zeros((nq, n_mu, n_mu), dtype=np.complex128)
    v_spheres = []

    sig = 0.55
    for iq in range(nq):
        q = q_full[iq]
        sp = spheres[iq]
        n_g = int(sp.shape[0])
        gvec_np[iq, :, :n_g] = sp.T
        K_cart = (q[None, :] + sp) @ bvec
        Z_gmu = np.exp(-0.5 * sig ** 2 * np.sum(K_cart ** 2, axis=1))[:, None] * np.exp(
            -1j * (K_cart @ r_mu_cart.T)
        )
        Z_gmu = (Z_gmu + 0.04 * (rng.standard_normal(Z_gmu.shape) + 1j * rng.standard_normal(Z_gmu.shape))) / np.sqrt(cell_volume)
        zeta_np[iq, :, :n_g] = Z_gmu.T

        v_q = _vcoul_single(
            gvecs=sp,
            qpt=q,
            bvec=bvec,
            cell_volume=cell_volume,
            sys_dim=sys_dim,
        )
        v_spheres.append(v_q)
        V = (Z_gmu.conj().T * v_q[None, :]) @ Z_gmu
        V = 0.5 * (V + V.conj().T)
        # Negative-definite Hermitian chi0_q yielding well-conditioned passive RPA W_q
        C = rng.standard_normal((n_mu, n_mu)) + 1j * rng.standard_normal((n_mu, n_mu))
        chi0 = -(C @ C.conj().T)
        v_norm = float(np.linalg.norm(V, 2))
        c_norm = float(np.linalg.norm(chi0, 2))
        chi0 *= 0.45 / max(v_norm * c_norm, 1e-12)
        W = np.linalg.solve(np.eye(n_mu) - V @ chi0, V)
        W = 0.5 * (W + W.conj().T)
        V_q[iq] = V
        chi0_q[iq] = chi0
        W_q[iq] = W

    # Slot 0 of Gamma is G=(0,0,0)
    assert np.all(spheres[0][0] == 0)
    G0 = zeta_np[0, :, 0].copy()

    # Smooth synthetic orbitals psi_parent_y (nk, nb, 1, n_mu)
    psi_parent_y = (
        rng.standard_normal((nq, n_bands, 1, n_mu))
        + 1j * rng.standard_normal((nq, n_bands, 1, n_mu))
    ) / np.sqrt(n_mu)

    return SimpleNamespace(
        bvec=bvec,
        avec=avec,
        bdot=bdot,
        cell_volume=cell_volume,
        geom=geom,
        kgrid=kgrid,
        q_full=q_full,
        rho_components=rho_components,
        spheres=spheres,
        gvec_np=gvec_np,
        ngk_np=ngk_np,
        zeta_np=zeta_np,
        v_spheres=v_spheres,
        V_q=V_q,
        chi0_q=chi0_q,
        W_q=W_q,
        G0=G0,
        psi_parent_y=psi_parent_y,
        r_mu_fft_idx=r_mu_fft_idx,
        fft_grid=fft_grid,
        n_mu=n_mu,
        n_bands=n_bands,
        n_occ=n_occ,
    )


def _make_dense_q0_block(
    *,
    Z_gmu: np.ndarray,
    v_body: np.ndarray,
    v0: float,
    chi0: np.ndarray,
    V: np.ndarray,
    W_body: np.ndarray,
    S_direct: np.ndarray,
    L_wing: np.ndarray,
    R_wing: np.ndarray,
    q0_frac: np.ndarray,
    bvec: np.ndarray,
    cell_volume: float,
):
    """Exact block inversion (E11)-(E13) returning ``(epsinv_mat, epsinv_00, S_eff)``."""
    q0c = np.asarray(q0_frac, dtype=np.float64) @ np.asarray(bvec, dtype=np.float64)
    wl = -q0c @ L_wing
    wr = -R_wing @ q0c
    chi_rpa = np.linalg.solve(np.eye(V.shape[0]) - chi0 @ V, chi0)
    u = wr + chi_rpa @ (V @ wr)
    ut = wl + (wl @ V) @ chi_rpa
    fold = complex(wl @ W_body @ wr)
    chi00 = float(cell_volume) * complex(q0c @ S_direct @ q0c)
    eps_m = 1.0 - float(v0) * (chi00 + fold)
    epsinv_00 = 1.0 / eps_m
    c = float(v0) / eps_m

    n_g = int(Z_gmu.shape[0])
    epsinv = np.eye(n_g, dtype=np.complex128)
    chi_q0 = chi_rpa + c * np.outer(u, ut)
    body = v_body[:, None] * (Z_gmu @ chi_q0 @ Z_gmu.conj().T)
    epsinv += body
    # Head and wings at index 0 (G = 0)
    epsinv[0, :] = 0.0
    epsinv[:, 0] = 0.0
    epsinv[0, 0] = epsinv_00
    w0b = v_body * (Z_gmu @ u) / eps_m
    wa0 = c * (Z_gmu.conj() @ ut)
    epsinv[1:, 0] = w0b[1:]
    epsinv[0, 1:] = wa0[1:]
    S_eff = S_direct + (L_wing @ W_body @ R_wing) / float(cell_volume)
    return epsinv, epsinv_00, S_eff


def _dense_tda_bse_eigenvalues(data: dict) -> np.ndarray:
    """Assemble and diagonalize the exact TDA singlet BSE Hamiltonian from loaded sharded data."""
    from common.collectives import gather_to_host
    from bse.bse_head import head_shifted_eps_c

    nkx, nky, nkz = int(data["nkx"]), int(data["nky"]), int(data["nkz"])
    nk = nkx * nky * nkz
    nv, nc, n_mu = int(data["n_val"]), int(data["n_cond"]), int(data["n_rmu"])

    eps_v = np.asarray(gather_to_host(data["eps_v"]))[:, :nv]
    eps_c = np.asarray(gather_to_host(head_shifted_eps_c(data["eps_c"], data)))[:, :nc]
    psi_v = np.asarray(gather_to_host(data["psi_v_Y"]))[:, :nv, 0, :n_mu]
    psi_c = np.asarray(gather_to_host(data["psi_c_X"]))[:, :nc, 0, :n_mu]
    V_q0 = np.asarray(gather_to_host(data["V_q0"]))[:n_mu, :n_mu]
    W_q = np.asarray(gather_to_host(data["W_q"]))[:n_mu, :n_mu].reshape(n_mu, n_mu, nkx, nky, nkz)

    # Index map k = (kx, ky, kz) -> flat index in lexicographic order
    k_tuples = list(itertools.product(range(nkx), range(nky), range(nkz)))
    dim = nk * nc * nv
    H = np.zeros((dim, dim), dtype=np.complex128)
    for ik, (kx, ky, kz) in enumerate(k_tuples):
        for ic in range(nc):
            for iv in range(nv):
                row = (ik * nc + ic) * nv + iv
                H[row, row] += eps_c[ik, ic] - eps_v[ik, iv]
                m_ex_k = np.conj(psi_c[ik, ic]) * psi_v[ik, iv]
                for ikp, (kxp, kyp, kzp) in enumerate(k_tuples):
                    qx = (kx - kxp) % nkx
                    qy = (ky - kyp) % nky
                    qz = (kz - kzp) % nkz
                    Wq = W_q[:, :, qx, qy, qz]
                    for icp in range(nc):
                        m_cc = np.conj(psi_c[ik, ic]) * psi_c[ikp, icp]
                        for ivp in range(nv):
                            col = (ikp * nc + icp) * nv + ivp
                            m_ex_kp = psi_c[ikp, icp] * np.conj(psi_v[ikp, ivp])
                            m_vv = psi_v[ik, iv] * np.conj(psi_v[ikp, ivp])
                            kx_val = (2.0 / nk) * (m_ex_k @ V_q0 @ m_ex_kp)
                            kd_val = (1.0 / nk) * (m_cc @ Wq @ m_vv)
                            H[row, col] += kx_val - kd_val
    H = 0.5 * (H + H.conj().T)
    return np.linalg.eigvalsh(H)


# ============================================================================
# Pathway A — 3D bulk semiconductor from an HF producer -> coarse & fine BSE
# ============================================================================


def test_pathway_a_3d_bulk_hf_producer_wings_w0lr_and_bse_eigenvalues(tmp_path):
    """3D bulk semiconductor HF bundle -> projected BGW bundle -> exact W_body,
    vhead/whead/S_cart_head, projected wings, Woodbury W0_lr, coarse BSE eigenvalue
    parity, and 3D kgrid_fine srlr compatibility."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import Bulk3D
    from wfn_loader import WfnLoader
    from file_io.restart_bundle import read_lr_channels, require_w0_series
    from gw.epsmat_export import run_epsmat_projection
    from bse.bse_loading import load_bse_data_from_restart_sharded
    from bse import bse_densify as BD

    mesh = _cpu_mesh()
    a_lat = 7.0
    bvec = (2.0 * np.pi / a_lat) * np.eye(3, dtype=np.float64)
    kgrid = (2, 2, 2)
    ecut_zeta = 4.5
    ecut_rho = 16.0
    sys = _build_rpa_system(
        bvec=bvec, kgrid=kgrid, sys_dim=3, ecut_zeta=ecut_zeta, ecut_rho=ecut_rho,
        n_mu=8, n_bands=4, n_occ=2, seed=101,
    )

    wfn_path = tmp_path / "WFN.h5"
    _, enk_ry = _write_synthetic_wfn(
        wfn_path, bvec=bvec, kgrid=kgrid, fft_grid=sys.fft_grid,
        ecutwfc=ecut_zeta, ecutrho=ecut_rho, rho_components=sys.rho_components,
        n_bands=4, n_occ=2, metallic=False,
    )
    gw_dir = tmp_path / "gw_hf"
    gw_in = gw_dir / "gw.in"
    gw_dir.mkdir(parents=True)
    gw_in.write_text(
        "[cohsex]\n"
        f"wfn_file = {wfn_path}\n"
        "sys_dim = 3\n"
        "nval = 2\n"
        "ncond = 2\n"
        "number_bands_chi = 4\n"
        "number_bands_SIGMA = 4\n"
        "mc_average_vcoul_body = false\n"
        f"bare_coulomb_cutoff = {ecut_zeta}\n"
        "compute_mode = x_only\n",
        encoding="utf-8",
    )
    _write_synthetic_zeta(
        gw_dir / "tmp" / "zeta_q.h5",
        wfn_path=wfn_path, zeta_np=sys.zeta_np, gvec_np=sys.gvec_np,
        ngk_np=sys.ngk_np, r_mu_fft_idx=sys.r_mu_fft_idx, fft_grid=sys.fft_grid,
        ecut_zeta=ecut_zeta,
    )
    hf_bundle = gw_dir / "tmp" / "interactions.h5"
    _write_synthetic_bundle(
        hf_bundle, mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=3,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=None, vhead=None, whead=None, S_cart_head=None,
        compute_mode="hf",
    )

    # Control: an HF bundle that carries W0_qmunu without whead/vhead fails GATE bse_q0_head!
    headless_bundle = tmp_path / "headless" / "tmp" / "interactions.h5"
    _write_synthetic_bundle(
        headless_bundle, mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=3,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=sys.W_q, vhead=None, whead=None, S_cart_head=None,
        compute_mode="hf",
    )
    with pytest.raises(ValueError, match="GATE bse_q0_head"):
        load_bse_data_from_restart_sharded(
            str(headless_bundle), n_val=2, n_cond=2, mesh_xy=mesh, input_file=str(gw_in),
        )

    # Build exact BGW eps0mat.h5 (with realistic dipole wings + large O(1) 3D head-wing body!) and epsmat.h5
    q0_vec = np.array([0.001, 0.0, 0.0], dtype=np.float64)
    rng_w = np.random.default_rng(102)
    L_true = 15.0 * (rng_w.standard_normal((3, sys.n_mu)) + 1j * rng_w.standard_normal((3, sys.n_mu)))
    R_true = L_true.conj().T
    S_direct_true = -0.35 * np.eye(3, dtype=np.complex128)

    from file_io import bgw_epsmat as be
    qg0 = be.q_gspace(sys.rho_components, sys.bdot, q0_vec, ecut_zeta, is_q0=True)
    g0_order = sys.rho_components[qg0.order[: qg0.nmtx]]
    lut0 = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[0])}
    idx0 = np.array([lut0[tuple(int(x) for x in g)] for g in g0_order], dtype=np.int64)
    Z0_gmu = sys.zeta_np[0, :, idx0]  # (nmtx, n_mu)
    v0_body = _vcoul_single(
        gvecs=g0_order, qpt=q0_vec, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3,
    )
    v0_head = float(v0_body[0])
    v0_body[0] = 0.0
    # Use the exact body V(q0+G) to build chi0_0 so V_q(Gamma) matches q0->0 limit cleanly
    # (here |q0| = 0.001 * 2pi/7 ~ 9e-4 bohr^-1, giving O(q0) difference from G-only V, < 1e-4)
    eps0_mat, epsinv_00_true, S_eff_true = _make_dense_q0_block(
        Z_gmu=Z0_gmu, v_body=v0_body, v0=v0_head, chi0=sys.chi0_q[0],
        V=sys.V_q[0], W_body=sys.W_q[0], S_direct=S_direct_true,
        L_wing=L_true, R_wing=R_true, q0_frac=q0_vec, bvec=bvec, cell_volume=sys.cell_volume,
    )

    eps_mats = []
    q_nz = sys.q_full[1:]
    for iq_nz in range(len(q_nz)):
        iq = iq_nz + 1
        q = q_nz[iq_nz]
        qgn = be.q_gspace(sys.rho_components, sys.bdot, q, ecut_zeta, is_q0=False)
        gn = sys.rho_components[qgn.order[: qgn.nmtx]]
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}
        idx = np.array([lut[tuple(int(x) for x in g)] for g in gn], dtype=np.int64)
        Zq = sys.zeta_np[iq, :, idx]  # (nmtx, n_mu)
        vq = _vcoul_single(gvecs=gn, qpt=q, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3)
        chi_rpa = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[iq] @ sys.V_q[iq], sys.chi0_q[iq])
        mat = np.eye(qgn.nmtx, dtype=np.complex128) + vq[:, None] * (Zq @ chi_rpa @ Zq.conj().T)
        eps_mats.append(mat[None, :, :])

    bgw_dir = tmp_path / "bgw_3d"
    _write_bgw_eps_pair(
        bgw_dir, wfn_path=wfn_path, rho_components=sys.rho_components, bdot=sys.bdot,
        kgrid=kgrid, icutv=0, ecuts=ecut_zeta,
        q0_list=q0_vec[None, :], eps0_mats=[eps0_mat[None, :, :]],
        q_nonzero=q_nz, eps_mats=eps_mats, freq_dep=0,
    )

    out_dir = tmp_path / "proj_3d"
    cfg = _make_epsmat_cfg(
        tmp_path,
        source_restart=gw_dir,
        parent_input_file=gw_in,
        output_dir=out_dir,
        bgw_reference=bgw_dir,
    )
    receipt = run_epsmat_projection(cfg, mesh)
    proj_bundle = receipt["path"]

    assert receipt["head_pathway"] == "bulk_3d"
    assert receipt["wings_projected"] is True
    assert receipt["w0_lr_written"] is True

    vc0_ref, _ = Bulk3D().q0_average(sys.geom, kgrid, epshead=1.0)
    vc0_ref = float(np.asarray(vc0_ref).real)
    whead_ref = vc0_ref * float(epsinv_00_true.real)
    assert np.isclose(receipt["vhead"].real, vc0_ref, rtol=1e-12, atol=1e-12)
    assert np.isclose(receipt["whead"][0].real, whead_ref, rtol=1e-12, atol=1e-12)

    # Verify HDF5 datasets, series provenance, wing-unfolded W_body, wings, and Woodbury W0_lr
    require_w0_series(proj_bundle, "w_rpa", consumer="test")
    with h5py.File(proj_bundle, "r") as f:
        W0_proj = f["W0_qmunu"][()]
        vhead_h5 = complex(f["vhead"][()])
        whead_h5 = f["whead"][()]
        S_cart_h5 = f["S_cart_head"][()]
        S_dir_h5 = f["S_cart_head_direct"][()]
        L_h5 = f["head_wing_L"][()]
        R_h5 = f["head_wing_R"][()]
        assert "anisotropy_note" in f["whead"].attrs
        assert f["whead"].attrs["screening_diagrams"] == "w_rpa"
        assert f["W0_lr"].attrs["screening_diagrams"] == "w_rpa"

    assert np.isclose(vhead_h5.real, vc0_ref, rtol=1e-12)
    assert np.isclose(whead_h5[0].real, whead_ref, rtol=1e-12)
    # All q != 0 match exact RPA W to machine precision; Gamma matches W_body to O(q0) after wing unfolding!
    np.testing.assert_allclose(W0_proj[1:], sys.W_q[1:], rtol=1e-9, atol=1e-9)
    rel_gamma = float(np.linalg.norm(W0_proj[0] - sys.W_q[0]) / np.linalg.norm(sys.W_q[0]))
    assert rel_gamma < 2e-3, f"Gamma W_body after wing unfolding drifted: rel={rel_gamma}"
    # Verify O(1) head-wing term WOULD have polluted Gamma if not unfolded
    q0c = q0_vec @ bvec
    wr_t = -R_true @ q0c
    p_true = sys.W_q[0] @ wr_t
    unfolded_shift = float(v0_head * epsinv_00_true.real) * np.linalg.norm(np.outer(p_true, p_true.conj()))
    assert unfolded_shift / np.linalg.norm(sys.W_q[0]) > 5e-3

    # Exact wing-fold identity and L/R recovery along q0
    np.testing.assert_allclose(R_h5, L_h5.conj().T, rtol=1e-12, atol=1e-12)
    S_reconstructed = S_dir_h5 + (L_h5 @ W0_proj[0] @ R_h5) / sys.cell_volume
    np.testing.assert_allclose(S_reconstructed, S_cart_h5, rtol=1e-11, atol=1e-11)
    # S_cart_head reproduces epsinv_00(q0) identically
    v_q0_bgw = v0_head * sys.cell_volume
    eps_check = 1.0 / (1.0 - v_q0_bgw * float(np.real(q0c @ S_cart_h5 @ q0c)))
    assert np.isclose(eps_check, epsinv_00_true.real, rtol=1e-11)

    # Exact Woodbury check on W0_lr for every q != 0
    lr = read_lr_channels(proj_bundle, mesh=mesh)
    assert lr is not None and lr["sys_dim"] == 3 and lr["P"].shape == (8, 1, 1)
    Ft_h = np.asarray(lr["Ft"])[:, :, : sys.n_mu]
    P_h = np.asarray(lr["P"])
    v_lr = np.asarray(lr["v"])
    for iq in range(1, len(sys.q_full)):
        assert P_h[iq, 0, 0].real <= 1e-10
        g_idx = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}[tuple(int(x) for x in lr["gvec"][iq, 0])]
        F_q = sys.zeta_np[iq, :, g_idx][None, :] / np.sqrt(sys.cell_volume)
        V_b = sys.V_q[iq] - v_lr[iq, 0] * (F_q.conj().T @ F_q)
        J_ref = np.linalg.solve(np.eye(sys.n_mu) - V_b @ sys.chi0_q[iq], V_b)
        D_q = 1.0 / (1.0 / v_lr[iq, 0] - P_h[iq, 0, 0])
        W_woodbury = J_ref + D_q * (Ft_h[iq].conj().T @ Ft_h[iq])
        np.testing.assert_allclose(W_woodbury, W0_proj[iq], rtol=1e-9, atol=1e-9)

    # Coarse BSE load & EXACT TDA BSE eigenvalue parity against a native LORRAX GW bundle!
    ref_bundle = tmp_path / "ref_gw" / "tmp" / "interactions.h5"
    _write_synthetic_bundle(
        ref_bundle, mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=3,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=sys.W_q, vhead=vc0_ref,
        whead=np.array([whead_ref + 0j]), S_cart_head=S_cart_h5,
        compute_mode="cohsex",
    )
    for q0_mode in ("rank1", "diagonal"):
        bse_proj = load_bse_data_from_restart_sharded(
            proj_bundle, n_val=2, n_cond=2, mesh_xy=mesh, input_file=str(gw_in), q0_head=q0_mode,
        )
        bse_ref = load_bse_data_from_restart_sharded(
            str(ref_bundle), n_val=2, n_cond=2, mesh_xy=mesh, input_file=str(gw_in), q0_head=q0_mode,
        )
        ev_proj = _dense_tda_bse_eigenvalues(bse_proj)
        ev_ref = _dense_tda_bse_eigenvalues(bse_ref)
        # Small O(q0) body discrepancy at Gamma scales as 1/nk -> < 1e-4 Ry on eigenvalues
        np.testing.assert_allclose(ev_proj, ev_ref, rtol=1e-3, atol=5e-4)

    # 3D kgrid_fine srlr head channel compatibility
    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        meta = SimpleNamespace(sys_dim=3)
        S_fine = BD.build_w_head_channel(
            wfn, sym, meta, {}, coarse_grid=kgrid, fine_grid=(4, 4, 4),
            whead=whead_ref, ref_grid=kgrid, input_file=str(gw_in),
            restart_file=proj_bundle, geometry=sys.geom, mesh=mesh,
        )
        assert S_fine.shape == (4, 4, 4) and np.all(np.isfinite(S_fine)) and float(S_fine[0, 0, 0]) > 0.0


# ============================================================================
# Pathway B — 2D slab (standard non-subsampled AND NNS subsampled) -> coarse & kgrid_fine
# ============================================================================


@pytest.mark.parametrize("nns_mode", ["standard", "nns_embedded", "nns_dat"])
def test_pathway_b_2d_slab_standard_and_nns_coarse_and_fine_bse(tmp_path, nns_mode):
    """2D slab (``sys_dim = 2``, ``icutv = 6``) standard single-q0 AND NNS subsampled
    (embedded ``subweights`` and sibling ``subweights.dat``) -> exact ``whead`` /
    ``S_cart_head`` / ``2*n_z+1`` ``W0_lr`` -> coarse BSE AND ``kgrid_fine`` ``srlr``."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import Slab2D
    from wfn_loader import WfnLoader
    from file_io import bgw_epsmat as be
    from file_io.restart_bundle import read_lr_channels, require_w0_series
    from gw.epsmat_export import run_epsmat_projection
    from gw.lr_channels import slab_shells
    from bse.bse_loading import load_bse_data_from_restart_sharded
    from bse import bse_densify as BD
    from common.collectives import device_put_process_local, gather_to_host
    from ffi import fft as ffi_fft

    mesh = _cpu_mesh()
    a_lat, l_z = 6.0, 20.0
    bvec = 2.0 * np.pi * np.array(
        [
            [1.0 / a_lat, 1.0 / (np.sqrt(3.0) * a_lat), 0.0],
            [0.0, 2.0 / (np.sqrt(3.0) * a_lat), 0.0],
            [0.0, 0.0, 1.0 / l_z],
        ],
        dtype=np.float64,
    )
    kgrid = (3, 3, 1)
    ecut_zeta = 4.0
    ecut_rho = 16.0
    sys = _build_rpa_system(
        bvec=bvec, kgrid=kgrid, sys_dim=2, ecut_zeta=ecut_zeta, ecut_rho=ecut_rho,
        n_mu=8, n_bands=4, n_occ=2, seed=202,
    )

    wfn_path = tmp_path / "WFN.h5"
    _, enk_ry = _write_synthetic_wfn(
        wfn_path, bvec=bvec, kgrid=kgrid, fft_grid=sys.fft_grid,
        ecutwfc=ecut_zeta, ecutrho=ecut_rho, rho_components=sys.rho_components,
        n_bands=4, n_occ=2, metallic=False,
    )
    gw_dir = tmp_path / "gw_2d_hf"
    gw_in = gw_dir / "gw.in"
    gw_dir.mkdir(parents=True)
    gw_in.write_text(
        "[cohsex]\n"
        f"wfn_file = {wfn_path}\n"
        "sys_dim = 2\n"
        "nval = 2\n"
        "ncond = 2\n"
        "number_bands_chi = 4\n"
        "number_bands_SIGMA = 4\n"
        "mc_average_vcoul_body = false\n"
        f"bare_coulomb_cutoff = {ecut_zeta}\n"
        "compute_mode = x_only\n",
        encoding="utf-8",
    )
    _write_synthetic_zeta(
        gw_dir / "tmp" / "zeta_q.h5",
        wfn_path=wfn_path, zeta_np=sys.zeta_np, gvec_np=sys.gvec_np,
        ngk_np=sys.ngk_np, r_mu_fft_idx=sys.r_mu_fft_idx, fft_grid=sys.fft_grid,
        ecut_zeta=ecut_zeta,
    )
    _write_synthetic_bundle(
        gw_dir / "tmp" / "interactions.h5",
        mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=2,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=None, vhead=None, whead=None, S_cart_head=None,
        compute_mode="hf",
    )

    # Exact 2D slab polarizability model: eps(q_par) = 1 - v_2D(q_par) * S_par * |q_par|^2
    s_par_true = -0.025
    S_cart_true = np.diag([s_par_true, s_par_true, 0.0]).astype(np.complex128)
    zc = np.pi / float(np.linalg.norm(bvec[2]))
    alpha_2d_true = -8.0 * np.pi * zc * s_par_true

    def _slab_v2d_ry_bohr3(qf):
        return float(
            _vcoul_single(
                gvecs=np.zeros((1, 3), dtype=np.int32),
                qpt=np.asarray(qf, dtype=np.float64),
                bvec=bvec,
                cell_volume=sys.cell_volume,
                sys_dim=2,
            )[0]
        ) * sys.cell_volume

    def _slab_epsinv_00(qf):
        qc = np.asarray(qf, dtype=np.float64) @ bvec
        q_par = float(np.hypot(qc[0], qc[1]))
        v2d = _slab_v2d_ry_bohr3(qf)
        return 1.0 / (1.0 - v2d * s_par_true * (q_par ** 2))

    # Build q0 body block (with small 2D wings)
    q0_body = np.array([0.001, 0.0, 0.0], dtype=np.float64)
    qg0 = be.q_gspace(sys.rho_components, sys.bdot, q0_body, ecut_zeta, is_q0=True)
    g0_ord = sys.rho_components[qg0.order[: qg0.nmtx]]
    lut0 = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[0])}
    idx0 = np.array([lut0[tuple(int(x) for x in g)] for g in g0_ord], dtype=np.int64)
    Z0_gmu = sys.zeta_np[0, :, idx0]
    v0_body = _vcoul_single(
        gvecs=g0_ord, qpt=q0_body, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=2,
    )
    v0_head = float(v0_body[0])
    v0_body[0] = 0.0
    rng_w = np.random.default_rng(203)
    L_2d = 0.01 * (rng_w.standard_normal((3, sys.n_mu)) + 1j * rng_w.standard_normal((3, sys.n_mu)))
    L_2d[2, :] = 0.0
    R_2d = L_2d.conj().T
    fold_2d = (L_2d @ sys.W_q[0] @ R_2d) / sys.cell_volume
    S_direct_2d = S_cart_true - fold_2d
    eps0_body, epsinv_00_body, _ = _make_dense_q0_block(
        Z_gmu=Z0_gmu, v_body=v0_body, v0=v0_head, chi0=sys.chi0_q[0],
        V=sys.V_q[0], W_body=sys.W_q[0], S_direct=S_direct_2d,
        L_wing=L_2d, R_wing=R_2d, q0_frac=q0_body, bvec=bvec, cell_volume=sys.cell_volume,
    )
    assert np.isclose(epsinv_00_body.real, _slab_epsinv_00(q0_body), rtol=1e-11)

    if nns_mode == "standard":
        q0_list = q0_body[None, :]
        eps0_mats = [eps0_body[None, :, :]]
        subsample = 0
        subweights = None
    else:
        # NNS subsampling: row 0 = q0 body, rows 1..nsub = 10-point radial Gauss-Legendre
        # quadrature on the equal-area mini-BZ disk (mimicking BGW's NNS Voronoi radial shells),
        # so the NNS weighted average matches vcoul.Slab2D's exact WS polygon integral to < 1%!
        bz_area_2d = float(abs(bvec[0, 0] * bvec[1, 1] - bvec[0, 1] * bvec[1, 0])) / float(kgrid[0] * kgrid[1])
        r_bz = np.sqrt(bz_area_2d / np.pi)
        gl_x, gl_w = np.polynomial.legendre.leggauss(10)
        radii = 0.5 * r_bz * (gl_x + 1.0)
        # Area fraction of radial ring 2*pi*r*dr / (pi*r_bz^2) = 2 * (r / r_bz) * (dr / r_bz)
        subweights = (radii / r_bz) * gl_w
        bvec_inv = np.linalg.inv(bvec)
        sub_qs = np.array(
            [np.array([r, 0.0, 0.0]) @ bvec_inv for r in radii],
            dtype=np.float64,
        )
        q0_list = np.vstack([q0_body[None, :], sub_qs])
        eps0_mats = [eps0_body[None, :, :]]
        for q_s in sub_qs:
            qgs = be.q_gspace(sys.rho_components, sys.bdot, q_s, ecut_zeta, is_q0=True)
            ms = np.eye(qgs.nmtx, dtype=np.complex128)
            ms[0, 0] = _slab_epsinv_00(q_s)
            eps0_mats.append(ms[None, :, :])
        subsample = 1

    # Nonzero q blocks for 3x3x1 grid (8 nonzero q points)
    eps_mats = []
    q_nz = sys.q_full[1:]
    for iq_nz in range(len(q_nz)):
        iq = iq_nz + 1
        q = q_nz[iq_nz]
        qgn = be.q_gspace(sys.rho_components, sys.bdot, q, ecut_zeta, is_q0=False)
        gn = sys.rho_components[qgn.order[: qgn.nmtx]]
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}
        idx = np.array([lut[tuple(int(x) for x in g)] for g in gn], dtype=np.int64)
        Zq = sys.zeta_np[iq, :, idx]
        vq = _vcoul_single(gvecs=gn, qpt=q, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=2)
        chi_rpa = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[iq] @ sys.V_q[iq], sys.chi0_q[iq])
        mat = np.eye(qgn.nmtx, dtype=np.complex128) + vq[:, None] * (Zq @ chi_rpa @ Zq.conj().T)
        eps_mats.append(mat[None, :, :])

    bgw_dir = tmp_path / f"bgw_2d_{nns_mode}"
    _write_bgw_eps_pair(
        bgw_dir, wfn_path=wfn_path, rho_components=sys.rho_components, bdot=sys.bdot,
        kgrid=kgrid, icutv=6, ecuts=ecut_zeta,
        q0_list=q0_list, eps0_mats=eps0_mats, q_nonzero=q_nz, eps_mats=eps_mats,
        freq_dep=0, subsample=subsample, subweights=subweights,
        write_subweights_dat=(nns_mode == "nns_dat"),
    )

    out_dir = tmp_path / f"proj_2d_{nns_mode}"
    cfg = _make_epsmat_cfg(
        tmp_path,
        source_restart=gw_dir,
        parent_input_file=gw_in,
        output_dir=out_dir,
        bgw_reference=bgw_dir,
        name=f"epsmat_2d_{nns_mode}.in",
    )
    receipt = run_epsmat_projection(cfg, mesh)
    proj_bundle = receipt["path"]

    expected_pathway = "slab_2d" if nns_mode == "standard" else "slab_2d_nns"
    assert receipt["head_pathway"] == expected_pathway
    assert receipt["w0_lr_written"] is True
    require_w0_series(proj_bundle, "w_rpa", consumer="test")

    vc0_2d, whead_slab_exact = Slab2D().q0_average(sys.geom, kgrid, S_cart=S_cart_true)
    vc0_2d = float(np.asarray(vc0_2d).real)
    whead_slab_exact = float(np.asarray(whead_slab_exact).real)
    assert np.isclose(receipt["vhead"].real, vc0_2d, rtol=1e-12)

    with h5py.File(proj_bundle, "r") as f:
        S_cart_h5 = f["S_cart_head"][()]
        whead_h5 = f["whead"][()]
        alpha_h5 = float(f["whead"].attrs["alpha_2d_bohr"])

    if nns_mode == "standard":
        assert np.isclose(alpha_h5, alpha_2d_true, rtol=1e-9)
        np.testing.assert_allclose(S_cart_h5.real, S_cart_true.real, rtol=1e-9, atol=1e-12)
        assert np.isclose(whead_h5[0].real, whead_slab_exact, rtol=1e-10)
    else:
        # Exact NNS weighted average sum_s w_s epsinv_00(q_s) v_2D(q_s) / sum_s w_s
        v2d_sub = np.array([_slab_v2d_ry_bohr3(q_s) for q_s in q0_list[1:]], dtype=np.float64)
        epsinv_sub = np.array([_slab_epsinv_00(q_s) for q_s in q0_list[1:]], dtype=np.float64)
        whead_nns_ref = float(np.sum(subweights * epsinv_sub * v2d_sub) / np.sum(subweights))
        assert np.isclose(whead_h5[0].real, whead_nns_ref, rtol=1e-12)
        # Midpoint mini-BZ quadrature also agrees closely with exact vcoul.Slab2D WS integral
        assert np.isclose(whead_h5[0].real, whead_slab_exact, rtol=0.05)
        assert np.isclose(alpha_h5, alpha_2d_true, rtol=1e-9)
        with h5py.File(proj_bundle, "r") as f_chk:
            assert int(f_chk["whead"].attrs["nsub"]) == len(subweights)

    # Verify 2D slab W0_lr has 2*n_z + 1 channels and satisfies exact Woodbury reconstruction
    n_z_exp = slab_shells(bvec)
    lr = read_lr_channels(proj_bundle, mesh=mesh)
    assert lr is not None
    assert lr["sys_dim"] == 2 and lr["n_z"] == n_z_exp
    assert lr["P"].shape == (9, 2 * n_z_exp + 1, 2 * n_z_exp + 1)
    Ft_h = np.asarray(lr["Ft"])[:, :, : sys.n_mu]
    P_h = np.asarray(lr["P"])
    v_lr = np.asarray(lr["v"])
    W0_proj = h5py.File(proj_bundle, "r")["W0_qmunu"][()]
    for iq in range(1, 9):
        lam_p = np.linalg.eigvalsh(P_h[iq])
        assert lam_p[-1] <= 1e-10
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}
        F_q = np.stack([sys.zeta_np[iq, :, lut[tuple(int(x) for x in g)]] for g in lr["gvec"][iq]], axis=0) / np.sqrt(sys.cell_volume)
        V_b = sys.V_q[iq] - (F_q.conj().T * v_lr[iq][None, :]) @ F_q
        J_ref = np.linalg.solve(np.eye(sys.n_mu) - V_b @ sys.chi0_q[iq], V_b)
        D_q = np.linalg.inv(np.diag(1.0 / v_lr[iq]) - P_h[iq])
        W_woodbury = J_ref + Ft_h[iq].conj().T @ D_q @ Ft_h[iq]
        np.testing.assert_allclose(W_woodbury, W0_proj[iq], rtol=1e-9, atol=1e-9)

    # Coarse BSE load succeeds cleanly!
    bse_coarse = load_bse_data_from_restart_sharded(
        proj_bundle, n_val=2, n_cond=2, mesh_xy=mesh, input_file=str(gw_in),
    )
    assert bse_coarse["w_loaded"] is True and bse_coarse["W_q"] is not None

    # Fine-grid kgrid_fine (6, 6, 1) 2D srlr BSE compatibility (head channel + _srlr_terms + densify_w_srlr)!
    fine_grid = (6, 6, 1)
    with WfnLoader(str(wfn_path), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        meta = SimpleNamespace(sys_dim=2)
        S_fine = BD.build_w_head_channel(
            wfn, sym, meta, {}, coarse_grid=kgrid, fine_grid=fine_grid,
            whead=float(whead_h5[0].real), ref_grid=kgrid, input_file=str(gw_in),
            restart_file=proj_bundle, geometry=sys.geom, mesh=mesh,
        )
        assert S_fine.shape == fine_grid and np.all(np.isfinite(S_fine)) and float(S_fine[0, 0, 0]) > 0.0
        centroid_frac = sys.r_mu_fft_idx / np.asarray(sys.fft_grid, dtype=np.float64)
        A_c, D_c, A_f, D_f = BD._srlr_terms(
            proj_bundle, wfn, sym, meta, {}, coarse_grid=kgrid, fine_grid=fine_grid,
            n_rmu=sys.n_mu, n_rmu_pad=sys.n_mu, mesh_xy=mesh,
            input_file=str(gw_in), centroid_frac=centroid_frac,
        )
        assert D_c.shape[0] == 9 and D_f.shape[0] == 36
        # Run actual densify_w_srlr on the coarse projected W_q (head-excluded)
        from common.ws_images import pair_ws_images

        emb = pair_ws_images(kgrid, sys.avec, centroid_frac, 2)
        W_c_5d = np.transpose(W0_proj, (1, 2, 0)).reshape(sys.n_mu, sys.n_mu, *kgrid)
        w_spec = P("x", "y", None, None, None)
        W_c_dev = device_put_process_local(W_c_5d, NamedSharding(mesh, w_spec))
        with ffi_fft.xla_reference():
            W_fine = BD.densify_w_srlr(
                W_c_dev, A_c, D_c, A_f, D_f,
                mesh_xy=mesh, w_spec=w_spec, fine_grid=fine_grid,
                embedding=emb, output="k",
            )
        W_fine_h = np.asarray(gather_to_host(W_fine))
        assert W_fine_h.shape == (sys.n_mu, sys.n_mu, 6, 6, 1)
        assert np.all(np.isfinite(W_fine_h))


# ============================================================================
# Pathway C — 3D metal (literal q0 = 0 finite head AND finite-q0 Thomas-Fermi)
# ============================================================================


def test_pathway_c_3d_metal_q0_zero_preserves_finite_head_and_wings(tmp_path):
    """3D metal with literal ``q0 = (0, 0, 0)`` keeps ``drop_head = False`` and
    preserves the finite ``G = 0`` head & wings directly inside ``W0_qmunu[Gamma]``,
    writing ``whead = 0`` (``metal_head_embedded = True``) so BSE does not double count."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import Bulk3D
    from file_io import bgw_epsmat as be
    from file_io.restart_bundle import (
        read_lr_channels, read_metadata, read_projected_screening,
    )
    from gw.epsmat_export import run_epsmat_projection
    from common.collectives import gather_to_host

    mesh = _cpu_mesh()
    a_lat = 7.0
    bvec = (2.0 * np.pi / a_lat) * np.eye(3, dtype=np.float64)
    kgrid = (2, 2, 2)
    ecut_zeta = 4.5
    ecut_rho = 16.0
    sys = _build_rpa_system(
        bvec=bvec, kgrid=kgrid, sys_dim=3, ecut_zeta=ecut_zeta, ecut_rho=ecut_rho,
        n_mu=8, n_bands=4, n_occ=2, seed=303,
    )

    wfn_path = tmp_path / "WFN_metal.h5"
    _, enk_ry = _write_synthetic_wfn(
        wfn_path, bvec=bvec, kgrid=kgrid, fft_grid=sys.fft_grid,
        ecutwfc=ecut_zeta, ecutrho=ecut_rho, rho_components=sys.rho_components,
        n_bands=4, n_occ=2, metallic=True,
    )
    gw_dir = tmp_path / "gw_metal"
    gw_in = gw_dir / "gw.in"
    gw_dir.mkdir(parents=True)
    gw_in.write_text(
        "[cohsex]\n"
        f"wfn_file = {wfn_path}\n"
        "sys_dim = 3\n"
        "nval = 2\n"
        "ncond = 2\n"
        "number_bands_chi = 4\n"
        "number_bands_SIGMA = 4\n"
        "mc_average_vcoul_body = false\n"
        f"bare_coulomb_cutoff = {ecut_zeta}\n"
        "compute_mode = x_only\n",
        encoding="utf-8",
    )
    _write_synthetic_zeta(
        gw_dir / "tmp" / "zeta_q.h5",
        wfn_path=wfn_path, zeta_np=sys.zeta_np, gvec_np=sys.gvec_np,
        ngk_np=sys.ngk_np, r_mu_fft_idx=sys.r_mu_fft_idx, fft_grid=sys.fft_grid,
        ecut_zeta=ecut_zeta,
    )
    _write_synthetic_bundle(
        gw_dir / "tmp" / "interactions.h5",
        mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=3,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=None, vhead=None, whead=None, S_cart_head=None,
        compute_mode="hf",
    )

    # Construct a passive metallic epsinv(q=0) WITH finite G=0 head AND nonzero metallic wings!
    q0_zero = np.zeros(3, dtype=np.float64)
    vc0_ref, _ = Bulk3D().q0_average(sys.geom, kgrid, epshead=1.0)
    vc0_ref = float(np.asarray(vc0_ref).real)
    v0_metal = vc0_ref / sys.cell_volume
    qg0 = be.q_gspace(sys.rho_components, sys.bdot, q0_zero, ecut_zeta, is_q0=True)
    g0_ord = sys.rho_components[qg0.order[: qg0.nmtx]]
    lut0 = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[0])}
    idx0 = np.array([lut0[tuple(int(x) for x in g)] for g in g0_ord], dtype=np.int64)
    Z0_gmu = sys.zeta_np[0, :, idx0]
    v_full_0 = _vcoul_single(
        gvecs=g0_ord, qpt=q0_zero, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3,
    )
    v_full_0[0] = v0_metal
    V_eff_0 = (Z0_gmu.conj().T * v_full_0[None, :]) @ Z0_gmu
    V_eff_0 = 0.5 * (V_eff_0 + V_eff_0.conj().T)
    # Build passive metallic response on the full (head + body) basis -> finite epsinv_00 < 1 & wings!
    rng_m = np.random.default_rng(304)
    Cm = rng_m.standard_normal((sys.n_mu, sys.n_mu)) + 1j * rng_m.standard_normal((sys.n_mu, sys.n_mu))
    chi0_m = -(Cm @ Cm.conj().T)
    chi0_m *= 0.8 / max(float(np.linalg.norm(V_eff_0, 2) * np.linalg.norm(chi0_m, 2)), 1e-12)
    chi_rpa_m = np.linalg.solve(np.eye(sys.n_mu) - chi0_m @ V_eff_0, chi0_m)
    eps0_metal = np.eye(qg0.nmtx, dtype=np.complex128) + v_full_0[:, None] * (Z0_gmu @ chi_rpa_m @ Z0_gmu.conj().T)
    assert 0.0 < eps0_metal[0, 0].real < 0.99
    assert float(np.linalg.norm(eps0_metal[1:, 0])) > 1e-4  # genuinely nonzero metallic wings

    W0_metal_truth = (Z0_gmu.conj().T @ (eps0_metal * v_full_0[None, :]) @ Z0_gmu)
    W0_dropped_wrong = sys.V_q[0] + (
        Z0_gmu[1:].conj().T @ ((eps0_metal[1:, 1:] - np.eye(qg0.nmtx - 1)) * v_full_0[None, 1:]) @ Z0_gmu[1:]
    )
    assert float(np.linalg.norm(W0_metal_truth - W0_dropped_wrong)) / float(np.linalg.norm(W0_metal_truth)) > 0.05

    eps_mats = []
    q_nz = sys.q_full[1:]
    for iq_nz in range(len(q_nz)):
        iq = iq_nz + 1
        q = q_nz[iq_nz]
        qgn = be.q_gspace(sys.rho_components, sys.bdot, q, ecut_zeta, is_q0=False)
        gn = sys.rho_components[qgn.order[: qgn.nmtx]]
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}
        idx = np.array([lut[tuple(int(x) for x in g)] for g in gn], dtype=np.int64)
        Zq = sys.zeta_np[iq, :, idx]
        vq = _vcoul_single(gvecs=gn, qpt=q, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3)
        chi_rpa = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[iq] @ sys.V_q[iq], sys.chi0_q[iq])
        mat = np.eye(qgn.nmtx, dtype=np.complex128) + vq[:, None] * (Zq @ chi_rpa @ Zq.conj().T)
        eps_mats.append(mat[None, :, :])

    bgw_dir = tmp_path / "bgw_metal_q0_zero"
    _write_bgw_eps_pair(
        bgw_dir, wfn_path=wfn_path, rho_components=sys.rho_components, bdot=sys.bdot,
        kgrid=kgrid, icutv=0, ecuts=ecut_zeta,
        q0_list=q0_zero[None, :], eps0_mats=[eps0_metal[None, :, :]],
        q_nonzero=q_nz, eps_mats=eps_mats, freq_dep=0, intraband_flag=1,
    )

    out_dir = tmp_path / "proj_metal_q0_zero"
    cfg = _make_epsmat_cfg(
        tmp_path,
        source_restart=gw_dir,
        parent_input_file=gw_in,
        output_dir=out_dir,
        bgw_reference=bgw_dir,
        head_mode="auto",
        name="epsmat_metal_q0_zero.in",
    )
    receipt = run_epsmat_projection(cfg, mesh)
    proj_bundle = receipt["path"]

    assert receipt["head_pathway"] == "metal_3d_q0_zero"
    assert receipt["w0_lr_written"] is False
    assert receipt["wings_projected"] is False
    assert np.isclose(receipt["vhead"].real, vc0_ref, rtol=1e-12)
    assert receipt["whead"][0] == 0.0

    with h5py.File(proj_bundle, "r") as f:
        W0_proj = f["W0_qmunu"][()]
        assert bool(f["whead"].attrs["metal_head_embedded"]) is True
        assert "S_cart_head" not in f
    assert read_lr_channels(proj_bundle, mesh=mesh) is None
    np.testing.assert_allclose(W0_proj[0], W0_metal_truth, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(W0_proj[1:], sys.W_q[1:], rtol=1e-9, atol=1e-9)

    # GW / COHSEX restart readers see the embedded finite G=0 head and whead=0 (no double counting)!
    meta = read_metadata(proj_bundle)
    assert meta["screened_ready"] is True
    assert np.isclose(complex(meta["bare_head"]).real, vc0_ref, rtol=1e-12)
    assert complex(meta["screened_head"][0]) == 0.0
    W_map, heads_map, _ = read_projected_screening(
        proj_bundle, {"static": 0j}, mesh, wedge=False,
    )
    W_loaded = np.asarray(gather_to_host(W_map["static"]))[:, : sys.n_mu, : sys.n_mu]
    np.testing.assert_allclose(W_loaded[0], W0_metal_truth, rtol=1e-9, atol=1e-9)
    assert np.isclose(heads_map["static"].real, eps0_metal[0, 0].real, rtol=1e-12)


def test_pathway_c_3d_metal_finite_q0_thomas_fermi(tmp_path):
    """3D metal with finite nonzero ``q0`` (detected via ``intraband_flag = 1`` or
    ``head_mode = metal``) computes Thomas-Fermi ``static_kappa2`` and ``whead``."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import Bulk3D
    from file_io import bgw_epsmat as be
    from gw.epsmat_export import run_epsmat_projection

    mesh = _cpu_mesh()
    a_lat = 7.0
    bvec = (2.0 * np.pi / a_lat) * np.eye(3, dtype=np.float64)
    kgrid = (2, 2, 2)
    ecut_zeta = 4.5
    ecut_rho = 16.0
    sys = _build_rpa_system(
        bvec=bvec, kgrid=kgrid, sys_dim=3, ecut_zeta=ecut_zeta, ecut_rho=ecut_rho,
        n_mu=8, n_bands=4, n_occ=2, seed=305,
    )
    wfn_path = tmp_path / "WFN_metal_tf.h5"
    _, enk_ry = _write_synthetic_wfn(
        wfn_path, bvec=bvec, kgrid=kgrid, fft_grid=sys.fft_grid,
        ecutwfc=ecut_zeta, ecutrho=ecut_rho, rho_components=sys.rho_components,
        n_bands=4, n_occ=2, metallic=True,
    )
    gw_dir = tmp_path / "gw_metal_tf"
    gw_in = gw_dir / "gw.in"
    gw_dir.mkdir(parents=True)
    gw_in.write_text(
        f"[cohsex]\nwfn_file = {wfn_path}\nsys_dim = 3\nnval = 2\nncond = 2\nnumber_bands_chi = 4\nnumber_bands_SIGMA = 4\nmc_average_vcoul_body = false\nbare_coulomb_cutoff = {ecut_zeta}\ncompute_mode = x_only\n",
        encoding="utf-8",
    )
    _write_synthetic_zeta(
        gw_dir / "tmp" / "zeta_q.h5",
        wfn_path=wfn_path, zeta_np=sys.zeta_np, gvec_np=sys.gvec_np,
        ngk_np=sys.ngk_np, r_mu_fft_idx=sys.r_mu_fft_idx, fft_grid=sys.fft_grid,
        ecut_zeta=ecut_zeta,
    )
    _write_synthetic_bundle(
        gw_dir / "tmp" / "interactions.h5",
        mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=3,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=None, vhead=None, whead=None, S_cart_head=None,
        compute_mode="hf",
    )

    q0_fin = np.array([0.002, 0.0, 0.0], dtype=np.float64)
    q0c = q0_fin @ bvec
    kappa2_true = 0.85  # bohr^-2
    q0_2 = float(np.dot(q0c, q0c))
    epsinv_00_tf = q0_2 / (q0_2 + kappa2_true)

    qg0 = be.q_gspace(sys.rho_components, sys.bdot, q0_fin, ecut_zeta, is_q0=True)
    g0_ord = sys.rho_components[qg0.order[: qg0.nmtx]]
    lut0 = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[0])}
    idx0 = np.array([lut0[tuple(int(x) for x in g)] for g in g0_ord], dtype=np.int64)
    Z0_gmu = sys.zeta_np[0, :, idx0]
    v0_body = _vcoul_single(
        gvecs=g0_ord, qpt=q0_fin, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3,
    )
    v0_body[0] = 0.0
    chi_rpa_0 = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[0] @ sys.V_q[0], sys.chi0_q[0])
    eps0_tf = np.eye(qg0.nmtx, dtype=np.complex128) + v0_body[:, None] * (Z0_gmu @ chi_rpa_0 @ Z0_gmu.conj().T)
    eps0_tf[0, :] = 0.0
    eps0_tf[:, 0] = 0.0
    eps0_tf[0, 0] = epsinv_00_tf

    eps_mats = []
    q_nz = sys.q_full[1:]
    for iq_nz in range(len(q_nz)):
        iq = iq_nz + 1
        q = q_nz[iq_nz]
        qgn = be.q_gspace(sys.rho_components, sys.bdot, q, ecut_zeta, is_q0=False)
        gn = sys.rho_components[qgn.order[: qgn.nmtx]]
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}
        idx = np.array([lut[tuple(int(x) for x in g)] for g in gn], dtype=np.int64)
        Zq = sys.zeta_np[iq, :, idx]
        vq = _vcoul_single(gvecs=gn, qpt=q, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3)
        chi_rpa = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[iq] @ sys.V_q[iq], sys.chi0_q[iq])
        mat = np.eye(qgn.nmtx, dtype=np.complex128) + vq[:, None] * (Zq @ chi_rpa @ Zq.conj().T)
        eps_mats.append(mat[None, :, :])

    bgw_dir = tmp_path / "bgw_metal_tf"
    _write_bgw_eps_pair(
        bgw_dir, wfn_path=wfn_path, rho_components=sys.rho_components, bdot=sys.bdot,
        kgrid=kgrid, icutv=0, ecuts=ecut_zeta,
        q0_list=q0_fin[None, :], eps0_mats=[eps0_tf[None, :, :]],
        q_nonzero=q_nz, eps_mats=eps_mats, freq_dep=0, intraband_flag=1,
    )
    out_dir = tmp_path / "proj_metal_tf"
    cfg = _make_epsmat_cfg(
        tmp_path,
        source_restart=gw_dir,
        parent_input_file=gw_in,
        output_dir=out_dir,
        bgw_reference=bgw_dir,
        head_mode="metal",
        name="epsmat_metal_tf.in",
    )
    receipt = run_epsmat_projection(cfg, mesh)
    assert receipt["head_pathway"] == "metal_3d_tf"
    assert receipt["w0_lr_written"] is False
    _, whead_tf_ref = Bulk3D().q0_average(sys.geom, kgrid, static_kappa2=kappa2_true)
    whead_tf_ref = float(np.asarray(whead_tf_ref).real)
    assert np.isclose(receipt["whead"][0].real, whead_tf_ref, rtol=1e-10)
    with h5py.File(receipt["path"], "r") as f:
        assert np.isclose(float(f["whead"].attrs["static_kappa2_bohr_m2"]), kappa2_true, rtol=1e-10)


# ============================================================================
# Pathway D — Static omega = 0 extraction from freq_dep = 1 (HL-PPM) & 2 (FF)
# ============================================================================


@pytest.mark.parametrize("freq_dep", [1, 2])
def test_pathway_d_hl_ppm_and_full_frequency_static_projection(tmp_path, freq_dep):
    """``freq_dep = 1`` (HL-PPM) and ``freq_dep = 2`` (full-frequency) extract exact
    static ``omega = 0`` (index 0) into ``W0_qmunu`` + BSE heads while ignoring
    higher frequency rows completely."""
    from file_io import bgw_epsmat as be
    from gw.epsmat_export import run_epsmat_projection
    from bse.bse_loading import load_bse_data_from_restart_sharded

    mesh = _cpu_mesh()
    a_lat = 7.0
    bvec = (2.0 * np.pi / a_lat) * np.eye(3, dtype=np.float64)
    kgrid = (2, 2, 2)
    ecut_zeta = 4.5
    ecut_rho = 16.0
    sys = _build_rpa_system(
        bvec=bvec, kgrid=kgrid, sys_dim=3, ecut_zeta=ecut_zeta, ecut_rho=ecut_rho,
        n_mu=8, n_bands=4, n_occ=2, seed=404 + freq_dep,
    )
    wfn_path = tmp_path / "WFN.h5"
    _, enk_ry = _write_synthetic_wfn(
        wfn_path, bvec=bvec, kgrid=kgrid, fft_grid=sys.fft_grid,
        ecutwfc=ecut_zeta, ecutrho=ecut_rho, rho_components=sys.rho_components,
        n_bands=4, n_occ=2, metallic=False,
    )
    gw_dir = tmp_path / "gw_hf"
    gw_in = gw_dir / "gw.in"
    gw_dir.mkdir(parents=True)
    gw_in.write_text(
        f"[cohsex]\nwfn_file = {wfn_path}\nsys_dim = 3\nnval = 2\nncond = 2\nnumber_bands_chi = 4\nnumber_bands_SIGMA = 4\nmc_average_vcoul_body = false\nbare_coulomb_cutoff = {ecut_zeta}\ncompute_mode = x_only\n",
        encoding="utf-8",
    )
    _write_synthetic_zeta(
        gw_dir / "tmp" / "zeta_q.h5",
        wfn_path=wfn_path, zeta_np=sys.zeta_np, gvec_np=sys.gvec_np,
        ngk_np=sys.ngk_np, r_mu_fft_idx=sys.r_mu_fft_idx, fft_grid=sys.fft_grid,
        ecut_zeta=ecut_zeta,
    )
    _write_synthetic_bundle(
        gw_dir / "tmp" / "interactions.h5",
        mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=3,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=None, vhead=None, whead=None, S_cart_head=None,
        compute_mode="hf",
    )

    freqs_ev = (
        np.array([[0.0, 0.0]], dtype=np.float64)
        if freq_dep == 1
        else np.array([[0.0, 0.0], [1.5, 0.1], [3.0, 0.1], [6.0, 0.2], [0.0, 12.0]], dtype=np.float64)
    )
    nfreq = len(freqs_ev)

    q0_vec = np.array([0.001, 0.0, 0.0], dtype=np.float64)
    qg0 = be.q_gspace(sys.rho_components, sys.bdot, q0_vec, ecut_zeta, is_q0=True)
    g0_ord = sys.rho_components[qg0.order[: qg0.nmtx]]
    lut0 = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[0])}
    idx0 = np.array([lut0[tuple(int(x) for x in g)] for g in g0_ord], dtype=np.int64)
    Z0_gmu = sys.zeta_np[0, :, idx0]
    v0_body = _vcoul_single(
        gvecs=g0_ord, qpt=q0_vec, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3,
    )
    v0_body[0] = 0.0
    chi_rpa_0 = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[0] @ sys.V_q[0], sys.chi0_q[0])
    eps0_static = np.eye(qg0.nmtx, dtype=np.complex128) + v0_body[:, None] * (Z0_gmu @ chi_rpa_0 @ Z0_gmu.conj().T)
    eps0_static[0, :] = 0.0
    eps0_static[:, 0] = 0.0
    eps0_static[0, 0] = 0.12 + 0j

    # Poison non-static frequency slots (> 0) with non-Hermitian / non-passive junk to prove only index 0 is read!
    eps0_stack = np.empty((nfreq, qg0.nmtx, qg0.nmtx), dtype=np.complex128)
    eps0_stack[0] = eps0_static
    for ifr in range(1, nfreq):
        eps0_stack[ifr] = (99.0 + 42.0j) * np.ones((qg0.nmtx, qg0.nmtx), dtype=np.complex128)

    eps_mats = []
    q_nz = sys.q_full[1:]
    for iq_nz in range(len(q_nz)):
        iq = iq_nz + 1
        q = q_nz[iq_nz]
        qgn = be.q_gspace(sys.rho_components, sys.bdot, q, ecut_zeta, is_q0=False)
        gn = sys.rho_components[qgn.order[: qgn.nmtx]]
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}
        idx = np.array([lut[tuple(int(x) for x in g)] for g in gn], dtype=np.int64)
        Zq = sys.zeta_np[iq, :, idx]
        vq = _vcoul_single(gvecs=gn, qpt=q, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3)
        chi_rpa = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[iq] @ sys.V_q[iq], sys.chi0_q[iq])
        mat0 = np.eye(qgn.nmtx, dtype=np.complex128) + vq[:, None] * (Zq @ chi_rpa @ Zq.conj().T)
        stack = np.empty((nfreq, qgn.nmtx, qgn.nmtx), dtype=np.complex128)
        stack[0] = mat0
        for ifr in range(1, nfreq):
            stack[ifr] = (-77.0 + 19.0j) * np.ones((qgn.nmtx, qgn.nmtx), dtype=np.complex128)
        eps_mats.append(stack)

    bgw_dir = tmp_path / f"bgw_fd{freq_dep}"
    _write_bgw_eps_pair(
        bgw_dir, wfn_path=wfn_path, rho_components=sys.rho_components, bdot=sys.bdot,
        kgrid=kgrid, icutv=0, ecuts=ecut_zeta,
        q0_list=q0_vec[None, :], eps0_mats=[eps0_stack],
        q_nonzero=q_nz, eps_mats=eps_mats, freq_dep=freq_dep, freqs_ev=freqs_ev,
    )

    out_dir = tmp_path / f"proj_fd{freq_dep}"
    cfg = _make_epsmat_cfg(
        tmp_path,
        source_restart=gw_dir,
        parent_input_file=gw_in,
        output_dir=out_dir,
        bgw_reference=bgw_dir,
        name=f"epsmat_fd{freq_dep}.in",
    )
    receipt = run_epsmat_projection(cfg, mesh)
    assert [f["dataset"] for f in receipt["frequencies"]] == ["W0_qmunu"]
    assert len(receipt["bgw_epsinv_head"]) == 1
    assert np.isclose(receipt["bgw_epsinv_head"][0].real, 0.12, atol=1e-12)

    with h5py.File(receipt["path"], "r") as f:
        assert "W0_qmunu" in f and "Wp_qmunu" not in f
        assert int(f["W0_qmunu"].attrs["bgw_freq_dep"]) == freq_dep
        assert "whead" in f and "vhead" in f and "S_cart_head" in f and "W0_lr" in f
        np.testing.assert_allclose(f["W0_qmunu"][1:], sys.W_q[1:], rtol=1e-9, atol=1e-9)

    bse_data = load_bse_data_from_restart_sharded(
        receipt["path"], n_val=2, n_cond=2, mesh_xy=mesh, input_file=str(gw_in),
    )
    assert bse_data["w_loaded"] is True


def test_pathway_d_gn_ppm_preserves_static_and_probe_and_nonzero_ff_refuses(tmp_path):
    """``freq_dep = 3`` (Godby-Needs PPM) still projects both ``W0_qmunu`` and
    ``Wp_qmunu`` plus 2-element ``whead``/``bgw_epsinv_head``; ``freq_dep = 2``
    with non-zero index-0 frequency refuses with ``GATE epsmat_project_freqs``."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import Bulk3D
    from file_io import bgw_epsmat as be
    from file_io.restart_bundle import read_projected_screening
    from gw.epsmat_export import run_epsmat_projection
    from common.collectives import gather_to_host

    mesh = _cpu_mesh()
    a_lat = 7.0
    bvec = (2.0 * np.pi / a_lat) * np.eye(3, dtype=np.float64)
    kgrid = (2, 2, 2)
    ecut_zeta = 4.5
    ecut_rho = 16.0
    sys = _build_rpa_system(
        bvec=bvec, kgrid=kgrid, sys_dim=3, ecut_zeta=ecut_zeta, ecut_rho=ecut_rho,
        n_mu=8, n_bands=4, n_occ=2, seed=409,
    )
    wfn_path = tmp_path / "WFN.h5"
    _, enk_ry = _write_synthetic_wfn(
        wfn_path, bvec=bvec, kgrid=kgrid, fft_grid=sys.fft_grid,
        ecutwfc=ecut_zeta, ecutrho=ecut_rho, rho_components=sys.rho_components,
        n_bands=4, n_occ=2, metallic=False,
    )
    gw_dir = tmp_path / "gw_gn"
    gw_in = gw_dir / "gw.in"
    gw_dir.mkdir(parents=True)
    gw_in.write_text(
        f"[cohsex]\nwfn_file = {wfn_path}\nsys_dim = 3\nnval = 2\nncond = 2\n"
        f"number_bands_chi = 4\nnumber_bands_SIGMA = 4\nmc_average_vcoul_body = false\n"
        f"bare_coulomb_cutoff = {ecut_zeta}\ncompute_mode = x_only\n",
        encoding="utf-8",
    )
    _write_synthetic_zeta(
        gw_dir / "tmp" / "zeta_q.h5",
        wfn_path=wfn_path, zeta_np=sys.zeta_np, gvec_np=sys.gvec_np,
        ngk_np=sys.ngk_np, r_mu_fft_idx=sys.r_mu_fft_idx, fft_grid=sys.fft_grid,
        ecut_zeta=ecut_zeta,
    )
    _write_synthetic_bundle(
        gw_dir / "tmp" / "interactions.h5",
        mesh=mesh, V_q=sys.V_q, G0=sys.G0, psi_parent_y=sys.psi_parent_y,
        enk_full=enk_ry, kgrid=kgrid, n_occ=2, sys_dim=3,
        bare_coulomb_cutoff=ecut_zeta, r_mu_fft_idx=sys.r_mu_fft_idx,
        fft_grid=sys.fft_grid, W0_q=None, vhead=None, whead=None, S_cart_head=None,
        compute_mode="hf",
    )

    from common.units import RYD_TO_EV
    wp_ry = 2.0
    freqs_gn = np.array([[0.0, 0.0], [0.0, wp_ry * RYD_TO_EV]], dtype=np.float64)
    q0_vec = np.array([0.001, 0.0, 0.0], dtype=np.float64)
    qg0 = be.q_gspace(sys.rho_components, sys.bdot, q0_vec, ecut_zeta, is_q0=True)
    g0_ord = sys.rho_components[qg0.order[: qg0.nmtx]]
    lut0 = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[0])}
    idx0 = np.array([lut0[tuple(int(x) for x in g)] for g in g0_ord], dtype=np.int64)
    Z0_gmu = sys.zeta_np[0, :, idx0]
    v0_body = _vcoul_single(gvecs=g0_ord, qpt=q0_vec, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3)
    v0_body[0] = 0.0
    chi_rpa_0 = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[0] @ sys.V_q[0], sys.chi0_q[0])
    chi_rpa_0p = np.linalg.solve(np.eye(sys.n_mu) - (0.4 * sys.chi0_q[0]) @ sys.V_q[0], 0.4 * sys.chi0_q[0])
    eps0_s = np.eye(qg0.nmtx, dtype=np.complex128) + v0_body[:, None] * (Z0_gmu @ chi_rpa_0 @ Z0_gmu.conj().T)
    eps0_p = np.eye(qg0.nmtx, dtype=np.complex128) + v0_body[:, None] * (Z0_gmu @ chi_rpa_0p @ Z0_gmu.conj().T)
    for m, hval in ((eps0_s, 0.12), (eps0_p, 0.55)):
        m[0, :] = 0.0
        m[:, 0] = 0.0
        m[0, 0] = hval

    eps_mats = []
    Wp_ref = np.zeros_like(sys.W_q)
    q_nz = sys.q_full[1:]
    for iq_nz in range(len(q_nz)):
        iq = iq_nz + 1
        q = q_nz[iq_nz]
        qgn = be.q_gspace(sys.rho_components, sys.bdot, q, ecut_zeta, is_q0=False)
        gn = sys.rho_components[qgn.order[: qgn.nmtx]]
        lut = {tuple(int(x) for x in g): i for i, g in enumerate(sys.spheres[iq])}
        idx = np.array([lut[tuple(int(x) for x in g)] for g in gn], dtype=np.int64)
        Zq = sys.zeta_np[iq, :, idx]
        vq = _vcoul_single(gvecs=gn, qpt=q, bvec=bvec, cell_volume=sys.cell_volume, sys_dim=3)
        c0 = np.linalg.solve(np.eye(sys.n_mu) - sys.chi0_q[iq] @ sys.V_q[iq], sys.chi0_q[iq])
        cp = np.linalg.solve(np.eye(sys.n_mu) - (0.4 * sys.chi0_q[iq]) @ sys.V_q[iq], 0.4 * sys.chi0_q[iq])
        Wp_ref[iq] = sys.V_q[iq] + sys.V_q[iq] @ cp @ sys.V_q[iq]
        m0 = np.eye(qgn.nmtx, dtype=np.complex128) + vq[:, None] * (Zq @ c0 @ Zq.conj().T)
        mp = np.eye(qgn.nmtx, dtype=np.complex128) + vq[:, None] * (Zq @ cp @ Zq.conj().T)
        eps_mats.append(np.stack([m0, mp], axis=0))

    bgw_gn = tmp_path / "bgw_gn"
    _write_bgw_eps_pair(
        bgw_gn, wfn_path=wfn_path, rho_components=sys.rho_components, bdot=sys.bdot,
        kgrid=kgrid, icutv=0, ecuts=ecut_zeta,
        q0_list=q0_vec[None, :], eps0_mats=[np.stack([eps0_s, eps0_p], axis=0)],
        q_nonzero=q_nz, eps_mats=eps_mats, freq_dep=3, freqs_ev=freqs_gn,
    )
    cfg = _make_epsmat_cfg(
        tmp_path, source_restart=gw_dir, parent_input_file=gw_in,
        output_dir=tmp_path / "proj_gn", bgw_reference=bgw_gn, name="eps_gn.in",
    )
    receipt = run_epsmat_projection(cfg, mesh)
    assert [f["dataset"] for f in receipt["frequencies"]] == ["W0_qmunu", "Wp_qmunu"]
    vc0_ref, _ = Bulk3D().q0_average(sys.geom, kgrid, epshead=1.0)
    vc0_ref = float(np.asarray(vc0_ref).real)
    assert np.allclose(np.asarray(receipt["whead"]).real, [vc0_ref * 0.12, vc0_ref * 0.55], rtol=1e-12)
    W_map, h_map, _ = read_projected_screening(
        receipt["path"], {"static": 0j, "probe": 1j * wp_ry}, mesh, wedge=False,
    )
    Wp_got = np.asarray(gather_to_host(W_map["probe"]))[:, : sys.n_mu, : sys.n_mu]
    np.testing.assert_allclose(Wp_got[1:], Wp_ref[1:], rtol=1e-9, atol=1e-9)
    assert np.isclose(h_map["static"].real, 0.12) and np.isclose(h_map["probe"].real, 0.55)

    # Non-zero index-0 frequency in freq_dep = 2 refuses with GATE epsmat_project_freqs
    bgw_bad = tmp_path / "bgw_bad_ff"
    _write_bgw_eps_pair(
        bgw_bad, wfn_path=wfn_path, rho_components=sys.rho_components, bdot=sys.bdot,
        kgrid=kgrid, icutv=0, ecuts=ecut_zeta,
        q0_list=q0_vec[None, :], eps0_mats=[np.stack([eps0_s, eps0_p], axis=0)],
        q_nonzero=q_nz, eps_mats=eps_mats, freq_dep=2,
        freqs_ev=np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64),
    )
    cfg_bad = _make_epsmat_cfg(
        tmp_path, source_restart=gw_dir, parent_input_file=gw_in,
        output_dir=tmp_path / "proj_bad_ff", bgw_reference=bgw_bad, name="eps_bad_ff.in",
    )
    with pytest.raises(ValueError, match="GATE epsmat_project_freqs"):
        run_epsmat_projection(cfg_bad, mesh)


def test_head_mode_config_validation_and_invalid_gate(tmp_path):
    """``EpsmatConfig.from_input_file`` validates ``head_mode`` and refuses unknown values by name."""
    for valid in ("auto", "insulator", "metal"):
        cfg = _make_epsmat_cfg(
            tmp_path,
            source_restart=tmp_path / "src",
            parent_input_file=tmp_path / "gw.in",
            output_dir=tmp_path / "out",
            bgw_reference=tmp_path / "bgw",
            head_mode=valid,
            name=f"eps_{valid}.in",
        )
        assert cfg.head_mode == valid
    with pytest.raises(ValueError, match="GATE epsmat_head_mode"):
        _make_epsmat_cfg(
            tmp_path,
            source_restart=tmp_path / "src",
            parent_input_file=tmp_path / "gw.in",
            output_dir=tmp_path / "out",
            bgw_reference=tmp_path / "bgw",
            head_mode="bogus",
            name="eps_bogus.in",
        )
