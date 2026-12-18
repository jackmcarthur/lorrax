"""Unit tests for ``file_io.qe2wfn`` (direct parallel QE *.save/ -> BGW WFN.h5 converter).

Covers:
1. Non-magnetic complex (nspin=1, nspinor=1) + chunked streaming + nbnd truncation + CLI.
2. Collinear spin-polarized (nspin=2, nspinor=1) with wfcup/wfcdw & LSDA XML layout.
3. Noncollinear SOC bispinor (nspin=1, nspinor=2) de-interleaving & WfnLoader round-trip.
4. gamma_only=.true. half-G unfolding (G=0 real, c(-G)=c*(G), norm=1) & flavor=1 real WFN.
5. Shifted k-grids, nonsymmorphic symmetries (tnp wrap, identity-first), cell_symmetry,
   and hybrid/EXX XML metadata parsing.
6. Exact mf_header parity against real committed pw2bgw+wfn2hdf fixtures
   (tests/hsuite/fixture and tests/hsuite/fixture_na).
7. Validation refusals (legacy .dat, USPP/PAW, bad norm, invalid flavor=1).
"""
from __future__ import annotations

import io
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import h5py
import numpy as np
import pytest

from ffi import _services

_services.ensure_on_path()

from file_io.mf_header import read_mf_header
from file_io.qe2wfn import (
    PreflightReport,
    _ProgressReporter,
    atomic_number,
    build_gspace_components,
    main,
    parse_qe_save,
    preflight_qe_save,
    qe_ft_to_bgw_tnp,
    qe_save_to_wfn_h5,
    unfold_gamma_only_gvecs,
)
from wfn_loader import WfnLoader


def _write_fortran_record(fh, payload: bytes) -> None:
    n = len(payload)
    marker = struct.pack("<i", n)
    fh.write(marker)
    fh.write(payload)
    fh.write(marker)


def _write_charge_density_dat(
    path: Path,
    mill: np.ndarray,
    bvec: np.ndarray,
    *,
    gamma_only: bool,
    nspin_cd: int,
    fortran_true: int = 1,
) -> None:
    ngm_g = int(mill.shape[0])
    with open(path, "wb") as fh:
        _write_fortran_record(fh, struct.pack("<3i", fortran_true if gamma_only else 0, ngm_g, nspin_cd))
        _write_fortran_record(fh, np.asarray(bvec, dtype="<f8").ravel().tobytes())
        _write_fortran_record(fh, np.ascontiguousarray(mill, dtype="<i4").tobytes())
        zeros = np.zeros((ngm_g,), dtype="<c16").tobytes()
        for _ in range(nspin_cd):
            _write_fortran_record(fh, zeros)


def _write_wfc_dat(
    path: Path,
    *,
    ik_1based: int,
    xk_cart_bohr: np.ndarray,
    ispin_1based: int,
    gamma_only: bool,
    scalef: float,
    bvec: np.ndarray,
    mill_k: np.ndarray,
    evc_flat: np.ndarray,
    npol: int,
    fortran_true: int = 1,
) -> None:
    nbnd = int(evc_flat.shape[0])
    igwx = int(mill_k.shape[0])
    with open(path, "wb") as fh:
        rec1 = struct.pack(
            "<i3diid",
            int(ik_1based),
            float(xk_cart_bohr[0]), float(xk_cart_bohr[1]), float(xk_cart_bohr[2]),
            int(ispin_1based),
            int(fortran_true if gamma_only else 0),
            float(scalef),
        )
        _write_fortran_record(fh, rec1)
        _write_fortran_record(fh, struct.pack("<4i", igwx, igwx, int(npol), nbnd))
        _write_fortran_record(fh, np.asarray(bvec, dtype="<f8").ravel().tobytes())
        _write_fortran_record(fh, np.ascontiguousarray(mill_k, dtype="<i4").tobytes())
        evc_le = np.ascontiguousarray(evc_flat, dtype="<f8")
        for ib in range(nbnd):
            _write_fortran_record(fh, evc_le[ib].tobytes())


# ---------------------------------------------------------------------------
# Synthetic QE *.save/ builder
# ---------------------------------------------------------------------------

def _fmt_vec(v) -> str:
    return " ".join(f"{float(x):.15E}" for x in v)


def _fmt_mat(m) -> str:
    return " ".join(f"{float(x):.15E}" for x in np.asarray(m, dtype=np.float64).ravel())


def _write_synthetic_qe_save(
    save_dir: Path,
    *,
    nspin: int = 1,
    nspinor: int = 1,
    spinorbit: bool = False,
    gamma_only: bool = False,
    kgrid: tuple[int, int, int] = (2, 2, 1),
    kshift_int: tuple[int, int, int] = (0, 0, 0),
    kpoints_crys: np.ndarray | None = None,
    kweights_bgw: np.ndarray | None = None,
    nbnd: int = 6,
    n_occ: int = 2,
    ecutwfc_ry: float = 4.0,
    ecutrho_ry: float = 16.0,
    fft_grid: tuple[int, int, int] = (8, 8, 8),
    alat: float = 10.0,
    avec_unit: np.ndarray | None = None,
    atoms: list[tuple[str, tuple[float, float, float]]] | None = None,
    symmetries: list[tuple[np.ndarray, np.ndarray, bool]] | None = None,
    ibrav: int = 0,
    hybrid: bool = False,
    assume_isolated: str = "none",
    write_charge_density: bool = True,
    fmt: str = "hdf5",
    fortran_true: int = 1,
    uspp: bool = False,
    paw: bool = False,
    wf_collected: bool = True,
    seed: int = 42,
) -> dict:
    """Create a complete, physically consistent synthetic QE ``*.save/`` directory."""
    rng = np.random.default_rng(seed)
    save_dir.mkdir(parents=True, exist_ok=True)

    if avec_unit is None:
        avec_unit = np.eye(3, dtype=np.float64)
    avec_bohr = avec_unit * alat
    # bvec in units of 2*pi/alat satisfies avec @ bvec.T == I
    bvec = np.linalg.inv(avec_unit).T
    blat = 2.0 * math.pi / alat

    if atoms is None:
        atoms = [("Si", (0.0, 0.0, 0.0)), ("Si", (0.25 * alat, 0.25 * alat, 0.25 * alat))]

    if symmetries is None:
        symmetries = [
            (np.eye(3, dtype=np.int32), np.zeros(3, dtype=np.float64), False),
        ]

    if kpoints_crys is None:
        if gamma_only:
            kpoints_crys = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
            kweights_bgw = np.array([1.0], dtype=np.float64)
        else:
            kpoints_crys = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
            kweights_bgw = np.array([0.25, 0.75], dtype=np.float64)
    else:
        kpoints_crys = np.asarray(kpoints_crys, dtype=np.float64)
        if kweights_bgw is None:
            kweights_bgw = np.full(kpoints_crys.shape[0], 1.0 / kpoints_crys.shape[0], dtype=np.float64)

    nrk = int(kpoints_crys.shape[0])
    nst = nspin * nspinor
    # QE XML weight convention: sum(wk_xml) = 2 / nst (2.0 for nspin=1,nspinor=1; 1.0 for LSDA/SOC)
    wk_xml = kweights_bgw * (2.0 / float(nst))
    kpoints_cart = kpoints_crys @ bvec  # units of 2*pi/alat

    # Charge-density G-vectors
    g_full = build_gspace_components(fft_grid, bvec, blat, ecutrho_ry)
    if gamma_only:
        half_mask = (
            (g_full[:, 0] > 0)
            | ((g_full[:, 0] == 0) & (g_full[:, 1] > 0))
            | ((g_full[:, 0] == 0) & (g_full[:, 1] == 0) & (g_full[:, 2] >= 0))
        )
        g_cd = g_full[half_mask]
    else:
        g_cd = g_full
    ngm_xml = int(g_cd.shape[0])

    if write_charge_density:
        nspin_cd = 4 if nspinor == 2 else nspin
        if fmt == "dat":
            _write_charge_density_dat(
                save_dir / "charge-density.dat",
                g_cd,
                bvec,
                gamma_only=gamma_only,
                nspin_cd=nspin_cd,
                fortran_true=fortran_true,
            )
        else:
            with h5py.File(save_dir / "charge-density.hdf5", "w") as fcd:
                fcd.attrs["gamma_only"] = ".TRUE." if gamma_only else ".FALSE."
                fcd.attrs["ngm_g"] = np.int32(ngm_xml)
                fcd.attrs["nspin"] = np.int32(nspin_cd)
                fcd.create_dataset("MillerIndices", data=g_cd.astype(np.int32))
                fcd.create_dataset("rhotot_g", data=np.zeros((2 * ngm_xml,), dtype=np.float64))

    # Build per-k G-spheres and orthonormal wavefunctions
    expected_gvecs_per_k: list[np.ndarray] = []
    expected_coeffs_per_k: list[np.ndarray] = []
    ngk_xml: list[int] = []

    for ik in range(nrk):
        kG_cart = (g_cd.astype(np.float64) + kpoints_crys[ik][None, :]) @ bvec
        ekin_ry = np.sum(kG_cart * kG_cart, axis=-1) * (blat ** 2)
        mill_k = g_cd[ekin_ry <= ecutwfc_ry].astype(np.int32)
        if mill_k.shape[0] < nbnd + 2:
            raise ValueError(f"Synthetic test sphere too small ({mill_k.shape[0]} G-vecs for nbnd={nbnd}).")
        igwx = int(mill_k.shape[0])
        ngk_xml.append(igwx)

        if gamma_only:
            # Generate orthonormal real-space states -> half-G with Im(c(0))=0 and |c(0)|^2 + 2 sum_{G>0} |c(G)|^2 = 1
            mill_full, src_idx, im_sign = unfold_gamma_only_gvecs(mill_k, bvec)
            ng_full = int(mill_full.shape[0])
            is_zero = np.all(mill_k == 0, axis=1)
            z_pos = int(np.flatnonzero(is_zero)[0])
            nz_mask = ~is_zero

            # Orthonormalize in the real vector representation [c_0, sqrt(2)*Re(c_{G>0}), sqrt(2)*Im(c_{G>0})]
            raw_real = rng.standard_normal((1 + 2 * (igwx - 1), nbnd))
            q_mat, _ = np.linalg.qr(raw_real)
            evc_complex = np.zeros((nbnd, igwx), dtype=np.complex128)
            for ib in range(nbnd):
                v = q_mat[:, ib]
                evc_complex[ib, z_pos] = v[0] + 0.0j
                re_nz = v[1 : 1 + (igwx - 1)] / math.sqrt(2.0)
                im_nz = v[1 + (igwx - 1) :] / math.sqrt(2.0)
                evc_complex[ib, nz_mask] = re_nz + 1j * im_nz

            evc_ri = np.empty((nbnd, 2 * igwx), dtype=np.float64)
            evc_ri[:, 0::2] = evc_complex.real
            evc_ri[:, 1::2] = evc_complex.imag
            if fmt == "dat":
                _write_wfc_dat(
                    save_dir / f"wfc{ik + 1}.dat",
                    ik_1based=ik + 1,
                    xk_cart_bohr=(kpoints_cart[ik] * blat),
                    ispin_1based=1,
                    gamma_only=True,
                    scalef=1.0,
                    bvec=bvec,
                    mill_k=mill_k,
                    evc_flat=evc_ri,
                    npol=1,
                    fortran_true=fortran_true,
                )
            else:
                with h5py.File(save_dir / f"wfc{ik + 1}.hdf5", "w") as fw:
                    fw.attrs["ik"] = np.int32(ik + 1)
                    fw.attrs["xk"] = (kpoints_cart[ik] * blat).astype(np.float64)
                    fw.attrs["ispin"] = np.int32(1)
                    fw.attrs["gamma_only"] = ".TRUE."
                    fw.attrs["scale_factor"] = np.float64(1.0)
                    fw.attrs["ngw"] = np.int32(igwx)
                    fw.attrs["igwx"] = np.int32(igwx)
                    fw.attrs["npol"] = np.int32(1)
                    fw.attrs["nbnd"] = np.int32(nbnd)
                    fw.create_dataset("MillerIndices", data=mill_k)
                    fw.create_dataset("evc", data=evc_ri)

            half_ri = evc_ri.reshape(nbnd, igwx, 2)
            full_ri = half_ri[:, src_idx, :].copy()
            full_ri[:, :, 1] *= im_sign[None, :]
            expected_gvecs_per_k.append(mill_full)
            expected_coeffs_per_k.append(full_ri[:, None, :, :])  # (nbnd, 1, ng_full, 2)
        elif nspin == 2:
            coeffs_k = np.empty((nbnd, 2, igwx, 2), dtype=np.float64)
            for ispin, tag in ((0, "up"), (1, "dw")):
                mat = rng.standard_normal((igwx, nbnd)) + 1j * rng.standard_normal((igwx, nbnd))
                q_mat, _ = np.linalg.qr(mat)
                c = q_mat.T  # (nbnd, igwx)
                evc_ri = np.empty((nbnd, 2 * igwx), dtype=np.float64)
                evc_ri[:, 0::2] = c.real
                evc_ri[:, 1::2] = c.imag
                if fmt == "dat":
                    _write_wfc_dat(
                        save_dir / f"wfc{tag}{ik + 1}.dat",
                        ik_1based=ik + 1,
                        xk_cart_bohr=(kpoints_cart[ik] * blat),
                        ispin_1based=ispin + 1,
                        gamma_only=False,
                        scalef=1.0,
                        bvec=bvec,
                        mill_k=mill_k,
                        evc_flat=evc_ri,
                        npol=1,
                        fortran_true=fortran_true,
                    )
                else:
                    with h5py.File(save_dir / f"wfc{tag}{ik + 1}.hdf5", "w") as fw:
                        fw.attrs["ik"] = np.int32(ik + 1)
                        fw.attrs["xk"] = (kpoints_cart[ik] * blat).astype(np.float64)
                        fw.attrs["ispin"] = np.int32(ispin + 1)
                        fw.attrs["gamma_only"] = ".FALSE."
                        fw.attrs["scale_factor"] = np.float64(1.0)
                        fw.attrs["ngw"] = np.int32(igwx)
                        fw.attrs["igwx"] = np.int32(igwx)
                        fw.attrs["npol"] = np.int32(1)
                        fw.attrs["nbnd"] = np.int32(nbnd)
                        fw.create_dataset("MillerIndices", data=mill_k)
                        fw.create_dataset("evc", data=evc_ri)
                coeffs_k[:, ispin, :, 0] = c.real
                coeffs_k[:, ispin, :, 1] = c.imag
            expected_gvecs_per_k.append(mill_k)
            expected_coeffs_per_k.append(coeffs_k)
        else:
            # nspin == 1, nspinor in (1, 2)
            mat = rng.standard_normal((nspinor * igwx, nbnd)) + 1j * rng.standard_normal((nspinor * igwx, nbnd))
            q_mat, _ = np.linalg.qr(mat)
            c = q_mat.T.reshape(nbnd, nspinor, igwx)
            # QE stores [spinor0_re/im(igwx), spinor1_re/im(igwx)] per band
            evc_ri = np.empty((nbnd, nspinor, igwx, 2), dtype=np.float64)
            evc_ri[:, :, :, 0] = c.real
            evc_ri[:, :, :, 1] = c.imag
            evc_flat = evc_ri.reshape(nbnd, 2 * nspinor * igwx)
            if fmt == "dat":
                _write_wfc_dat(
                    save_dir / f"wfc{ik + 1}.dat",
                    ik_1based=ik + 1,
                    xk_cart_bohr=(kpoints_cart[ik] * blat),
                    ispin_1based=1,
                    gamma_only=False,
                    scalef=1.0,
                    bvec=bvec,
                    mill_k=mill_k,
                    evc_flat=evc_flat,
                    npol=nspinor,
                    fortran_true=fortran_true,
                )
            else:
                with h5py.File(save_dir / f"wfc{ik + 1}.hdf5", "w") as fw:
                    fw.attrs["ik"] = np.int32(ik + 1)
                    fw.attrs["xk"] = (kpoints_cart[ik] * blat).astype(np.float64)
                    fw.attrs["ispin"] = np.int32(1)
                    fw.attrs["gamma_only"] = ".FALSE."
                    fw.attrs["scale_factor"] = np.float64(1.0)
                    fw.attrs["ngw"] = np.int32(igwx)
                    fw.attrs["igwx"] = np.int32(igwx)
                    fw.attrs["npol"] = np.int32(nspinor)
                    fw.attrs["nbnd"] = np.int32(nbnd)
                    fw.create_dataset("MillerIndices", data=mill_k)
                    fw.create_dataset("evc", data=evc_flat)
            expected_gvecs_per_k.append(mill_k)
            expected_coeffs_per_k.append(evc_ri)

    # Synthetic eigenvalues (Ha) and occupations
    evals_ha = np.empty((nspin, nrk, nbnd), dtype=np.float64)
    occs = np.zeros((nspin, nrk, nbnd), dtype=np.float64)
    for ispin in range(nspin):
        for ik in range(nrk):
            evals_ha[ispin, ik] = np.linspace(-0.5 + 0.03 * ispin + 0.01 * ik, 0.8 + 0.02 * ik, nbnd)
            occ_count = max(1, n_occ - ispin)
            occs[ispin, ik, :occ_count] = 1.0

    # Assemble XML
    lsda_str = "true" if nspin == 2 else "false"
    noncolin_str = "true" if nspinor == 2 else "false"
    soc_str = "true" if spinorbit else "false"
    gamma_str = "true" if gamma_only else "false"
    bravais_attr = f' bravais_index="{ibrav}"' if ibrav != 0 else ""

    atoms_xml = "\n".join(
        f'        <atom name="{sym}" index="{idx}">{_fmt_vec(pos)}</atom>'
        for idx, (sym, pos) in enumerate(atoms, start=1)
    )
    sym_xml_parts = []
    for rot, ft, tr in symmetries:
        tr_attr = ' time_reversal="true"' if tr else ' time_reversal="false"'
        sym_xml_parts.append(
            f"      <symmetry>\n"
            f'        <info name="op"{tr_attr}>crystal_symmetry</info>\n'
            f'        <rotation rank="2" dims="3 3">{_fmt_mat(rot)}</rotation>\n'
            f"        <fractional_translation>{_fmt_vec(ft)}</fractional_translation>\n"
            f"      </symmetry>"
        )
    syms_xml = "\n".join(sym_xml_parts)

    if gamma_only:
        start_kp_xml = "        <gamma/>"
    else:
        start_kp_xml = (
            f'        <monkhorst_pack nk1="{kgrid[0]}" nk2="{kgrid[1]}" nk3="{kgrid[2]}" '
            f'k1="{kshift_int[0]}" k2="{kshift_int[1]}" k3="{kshift_int[2]}">Monkhorst-Pack</monkhorst_pack>'
        )

    nbnd_tags = (
        f"      <nbnd_up>{nbnd}</nbnd_up>\n      <nbnd_dw>{nbnd}</nbnd_dw>"
        if nspin == 2 else f"      <nbnd>{nbnd}</nbnd>"
    )

    ks_parts = []
    for ik in range(nrk):
        if nspin == 2:
            ev_vec = np.concatenate([evals_ha[0, ik], evals_ha[1, ik]])
            oc_vec = np.concatenate([occs[0, ik], occs[1, ik]])
        else:
            ev_vec = evals_ha[0, ik]
            oc_vec = occs[0, ik]
        ks_parts.append(
            f"      <ks_energies>\n"
            f'        <k_point weight="{wk_xml[ik]:.16E}">{_fmt_vec(kpoints_cart[ik])}</k_point>\n'
            f"        <npw>{ngk_xml[ik]}</npw>\n"
            f'        <eigenvalues size="{ev_vec.size}">{_fmt_vec(ev_vec)}</eigenvalues>\n'
            f'        <occupations size="{oc_vec.size}">{_fmt_vec(oc_vec)}</occupations>\n'
            f"      </ks_energies>"
        )
    ks_xml = "\n".join(ks_parts)

    hybrid_xml = ""
    if hybrid:
        hybrid_xml = (
            "      <hybrid>\n"
            '        <qpoint_grid nq1="2" nq2="2" nq3="2"/>\n'
            "        <ecutfock>2.000000000000000E+001</ecutfock>\n"
            "        <exx_fraction>2.500000000000000E-001</exx_fraction>\n"
            "        <screening_parameter>1.060000000000000E-001</screening_parameter>\n"
            "        <exxdiv_treatment>gygi-baldereschi</exxdiv_treatment>\n"
            "        <x_gamma_extrapolation>true</x_gamma_extrapolation>\n"
            "        <ecutvcut>3.500000000000000E-001</ecutvcut>\n"
            "      </hybrid>\n"
        )
    func_name = "HSE" if hybrid else "PBE"
    bc_xml = (
        f"    <boundary_conditions><assume_isolated>{assume_isolated}</assume_isolated></boundary_conditions>\n"
        if assume_isolated != "none" else ""
    )

    xml_text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<qes:espresso xmlns:qes="http://www.quantum-espresso.org/ns/qes/qes-1.0" Units="Hartree atomic units">\n'
        "  <input>\n"
        "    <control_variables><calculation>nscf</calculation></control_variables>\n"
        "    <symmetry_flags>\n"
        "      <nosym>false</nosym>\n"
        "      <noinv>false</noinv>\n"
        "      <no_t_rev>false</no_t_rev>\n"
        "      <force_symmorphic>false</force_symmorphic>\n"
        "    </symmetry_flags>\n"
        "  </input>\n"
        "  <output>\n"
        "    <convergence_info>\n"
        f"      <wf_collected>{'true' if wf_collected else 'false'}</wf_collected>\n"
        "    </convergence_info>\n"
        "    <algorithmic_info>\n"
        f"      <uspp>{'true' if uspp else 'false'}</uspp>\n"
        f"      <paw>{'true' if paw else 'false'}</paw>\n"
        "    </algorithmic_info>\n"
        f'    <atomic_structure nat="{len(atoms)}" alat="{alat:.15f}"{bravais_attr}>\n'
        "      <atomic_positions>\n"
        f"{atoms_xml}\n"
        "      </atomic_positions>\n"
        "      <cell>\n"
        f"        <a1>{_fmt_vec(avec_bohr[0])}</a1>\n"
        f"        <a2>{_fmt_vec(avec_bohr[1])}</a2>\n"
        f"        <a3>{_fmt_vec(avec_bohr[2])}</a3>\n"
        "      </cell>\n"
        "    </atomic_structure>\n"
        "    <symmetries>\n"
        f"      <nsym>{len(symmetries)}</nsym>\n"
        f"      <nrot>{len(symmetries)}</nrot>\n"
        f"{syms_xml}\n"
        "    </symmetries>\n"
        "    <basis_set>\n"
        f"      <gamma_only>{gamma_str}</gamma_only>\n"
        f"      <ecutwfc>{ecutwfc_ry / 2.0:.15E}</ecutwfc>\n"
        f"      <ecutrho>{ecutrho_ry / 2.0:.15E}</ecutrho>\n"
        f'      <fft_grid nr1="{fft_grid[0]}" nr2="{fft_grid[1]}" nr3="{fft_grid[2]}"/>\n'
        f"      <ngm>{ngm_xml}</ngm>\n"
        "      <reciprocal_lattice>\n"
        f"        <b1>{_fmt_vec(bvec[0])}</b1>\n"
        f"        <b2>{_fmt_vec(bvec[1])}</b2>\n"
        f"        <b3>{_fmt_vec(bvec[2])}</b3>\n"
        "      </reciprocal_lattice>\n"
        "    </basis_set>\n"
        "    <dft>\n"
        f"      <functional>{func_name}</functional>\n"
        f"{hybrid_xml}"
        "    </dft>\n"
        f"{bc_xml}"
        "    <magnetization>\n"
        f"      <lsda>{lsda_str}</lsda>\n"
        f"      <noncolin>{noncolin_str}</noncolin>\n"
        f"      <spinorbit>{soc_str}</spinorbit>\n"
        f"      <do_magnetization>{'true' if (nspin == 2 or nspinor == 2) else 'false'}</do_magnetization>\n"
        "    </magnetization>\n"
        "    <band_structure>\n"
        f"      <lsda>{lsda_str}</lsda>\n"
        f"      <noncolin>{noncolin_str}</noncolin>\n"
        f"      <spinorbit>{soc_str}</spinorbit>\n"
        f"{nbnd_tags}\n"
        f"      <nelec>{float(n_occ * (2.0 / nst)):.15E}</nelec>\n"
        "      <starting_k_points>\n"
        f"{start_kp_xml}\n"
        "      </starting_k_points>\n"
        f"      <nks>{nrk}</nks>\n"
        f"{ks_xml}\n"
        "    </band_structure>\n"
        "  </output>\n"
        "</qes:espresso>\n"
    )
    (save_dir / "data-file-schema.xml").write_text(xml_text, encoding="utf-8")

    return {
        "g_full": g_full,
        "expected_gvecs": np.concatenate(expected_gvecs_per_k, axis=0),
        "expected_coeffs": np.concatenate(expected_coeffs_per_k, axis=2),
        "expected_ngk": np.array([g.shape[0] for g in expected_gvecs_per_k], dtype=np.int32),
        "evals_ry": 2.0 * evals_ha,
        "occs": occs,
        "kpoints_crys": kpoints_crys,
        "kweights_bgw": kweights_bgw,
    }


_REQUIRED_BGW_DATASETS = {
    "mf_header/versionnumber": ((), np.int32),
    "mf_header/flavor": ((), np.int32),
    "mf_header/kpoints/nspin": ((), np.int32),
    "mf_header/kpoints/nspinor": ((), np.int32),
    "mf_header/kpoints/nrk": ((), np.int32),
    "mf_header/kpoints/mnband": ((), np.int32),
    "mf_header/kpoints/ngkmax": ((), np.int32),
    "mf_header/kpoints/ecutwfc": ((), np.float64),
    "mf_header/kpoints/kgrid": ((3,), np.int32),
    "mf_header/kpoints/shift": ((3,), np.float64),
    "mf_header/gspace/ng": ((), np.int32),
    "mf_header/gspace/ecutrho": ((), np.float64),
    "mf_header/gspace/FFTgrid": ((3,), np.int32),
    "mf_header/symmetry/ntran": ((), np.int32),
    "mf_header/symmetry/cell_symmetry": ((), np.int32),
    "mf_header/symmetry/mtrx": ((48, 3, 3), np.int32),
    "mf_header/symmetry/tnp": ((48, 3), np.float64),
    "mf_header/crystal/celvol": ((), np.float64),
    "mf_header/crystal/recvol": ((), np.float64),
    "mf_header/crystal/alat": ((), np.float64),
    "mf_header/crystal/blat": ((), np.float64),
    "mf_header/crystal/nat": ((), np.int32),
    "mf_header/crystal/avec": ((3, 3), np.float64),
    "mf_header/crystal/bvec": ((3, 3), np.float64),
    "mf_header/crystal/adot": ((3, 3), np.float64),
    "mf_header/crystal/bdot": ((3, 3), np.float64),
}


def _assert_bgw_schema(h5_path: Path) -> None:
    with h5py.File(h5_path, "r") as f:
        for ds_path, (shape, dtype) in _REQUIRED_BGW_DATASETS.items():
            assert ds_path in f, f"Missing BGW dataset {ds_path}"
            ds = f[ds_path]
            assert ds.shape == shape, f"{ds_path}: shape {ds.shape} != {shape}"
            assert ds.dtype == np.dtype(dtype), f"{ds_path}: dtype {ds.dtype} != {dtype}"
            assert ds.chunks is None, f"{ds_path}: expected contiguous dataset"
        assert f["wfns/coeffs"].chunks is None
        assert f["wfns/coeffs"].dtype == np.float64
        assert f["wfns/gvecs"].dtype == np.int32


# ---------------------------------------------------------------------------
# 1. Non-magnetic complex + truncation + CLI + WfnLoader round-trip
# ---------------------------------------------------------------------------

def test_nonmagnetic_complex_and_wfn_loader_roundtrip(tmp_path):
    save_dir = tmp_path / "si.save"
    ref = _write_synthetic_qe_save(
        save_dir,
        nspin=1,
        nspinor=1,
        kgrid=(2, 1, 1),
        kpoints_crys=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        kweights_bgw=np.array([0.5, 0.5]),
        nbnd=6,
        n_occ=2,
        seed=101,
    )
    out_wfn = tmp_path / "WFN.h5"

    # Exercise CLI main() with --verify-norm and --copy-schema
    rc = main([
        "--save-dir", str(save_dir),
        "--out", str(out_wfn),
        "--chunk-mb", "1",
        "--verify-norm",
        "--copy-schema",
        "--quiet",
    ])
    assert rc == 0
    assert (tmp_path / "data-file-schema.xml").is_file()
    _assert_bgw_schema(out_wfn)

    with h5py.File(out_wfn, "r") as f:
        np.testing.assert_array_equal(f["mf_header/gspace/components"][:], ref["g_full"])
        np.testing.assert_array_equal(f["mf_header/kpoints/ngk"][:], ref["expected_ngk"])
        np.testing.assert_array_equal(f["wfns/gvecs"][:], ref["expected_gvecs"])
        np.testing.assert_array_equal(f["wfns/coeffs"][:], ref["expected_coeffs"])
        np.testing.assert_allclose(f["mf_header/kpoints/el"][:], ref["evals_ry"], atol=1e-13)
        np.testing.assert_allclose(f["mf_header/kpoints/occ"][:], ref["occs"], atol=1e-15)
        np.testing.assert_allclose(f["mf_header/kpoints/rk"][:], ref["kpoints_crys"], atol=1e-14)
        np.testing.assert_allclose(f["mf_header/kpoints/w"][:], ref["kweights_bgw"], atol=1e-14)
        np.testing.assert_array_equal(f["mf_header/kpoints/ifmin"][:], [[1, 1]])
        np.testing.assert_array_equal(f["mf_header/kpoints/ifmax"][:], [[2, 2]])

    # Round-trip through LORRAX's actual WfnLoader + QE schema authentication
    with WfnLoader(out_wfn, backend="eager", qe_schema=save_dir / "data-file-schema.xml") as loader:
        binding = loader.resolve_qe_symmetry()
        assert binding is not None
        assert loader.nkpts == 2
        assert loader.nbands == 6
        assert loader.nspin == 1
        assert loader.nspinor == 1
        psi_ibz = np.asarray(loader.load(bands=(0, 6), k="ibz"))
        starts = np.concatenate(([0], np.cumsum(ref["expected_ngk"])))
        for ik in range(2):
            ngk_i = int(ref["expected_ngk"][ik])
            got = psi_ibz[ik, :, 0, :ngk_i]
            raw = ref["expected_coeffs"][:, 0, starts[ik] : starts[ik + 1], :]
            want = raw[..., 0] + 1j * raw[..., 1]
            np.testing.assert_allclose(got, want, atol=0.0)

    # Test --nbnd truncation + tiny chunk fallback path
    out_trunc = tmp_path / "WFN_trunc.h5"
    res = qe_save_to_wfn_h5(
        save_dir, out_trunc, nbnd=4, chunk_mb=1e-4, verify_norm=True, verbose=False,
    )
    assert res.coeffs_shape[0] == 4
    assert res.max_norm_err is not None and res.max_norm_err < 1e-13
    with h5py.File(out_trunc, "r") as f:
        assert int(f["mf_header/kpoints/mnband"][()]) == 4
        np.testing.assert_array_equal(f["wfns/coeffs"][:], ref["expected_coeffs"][:4])


# ---------------------------------------------------------------------------
# 2. Collinear spin-polarized (nspin=2, nspinor=1)
# ---------------------------------------------------------------------------

def test_collinear_spin_polarized_wfcup_wfcdw(tmp_path):
    save_dir = tmp_path / "fe_lsda.save"
    ref = _write_synthetic_qe_save(
        save_dir,
        nspin=2,
        nspinor=1,
        atoms=[("Fe1", (0.0, 0.0, 0.0)), ("Fe2", (5.0, 5.0, 5.0))],
        nbnd=5,
        n_occ=3,
        seed=202,
    )
    out_wfn = tmp_path / "WFN_lsda.h5"
    res = qe_save_to_wfn_h5(save_dir, out_wfn, verify_norm=True, verbose=False)
    _assert_bgw_schema(out_wfn)
    assert res.max_norm_err is not None and res.max_norm_err < 1e-13

    mf = read_mf_header(out_wfn)
    assert int(mf.nspin) == 2
    assert int(mf.nspinor) == 1
    assert mf.energies.shape == (2, 2, 5)
    assert mf.occs.shape == (2, 2, 5)
    np.testing.assert_array_equal(mf.ifmin, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(mf.ifmax, [[3, 3], [2, 2]])
    np.testing.assert_array_equal(mf.atom_types, [26, 26])
    np.testing.assert_allclose(mf.kweights.sum(), 1.0, atol=1e-14)
    np.testing.assert_allclose(mf.energies, ref["evals_ry"], atol=1e-13)

    with h5py.File(out_wfn, "r") as f:
        coeffs = f["wfns/coeffs"][:]
        assert coeffs.shape == (5, 2, int(ref["expected_ngk"].sum()), 2)
        np.testing.assert_array_equal(coeffs, ref["expected_coeffs"])
        # Spin-up and spin-down channels must be distinct
        assert not np.allclose(coeffs[:, 0], coeffs[:, 1])


# ---------------------------------------------------------------------------
# 3. Noncollinear SOC bispinor (nspin=1, nspinor=2) + WfnLoader round-trip
# ---------------------------------------------------------------------------

def test_noncollinear_soc_bispinor_and_wfn_loader(tmp_path):
    save_dir = tmp_path / "soc.save"
    ref = _write_synthetic_qe_save(
        save_dir,
        nspin=1,
        nspinor=2,
        spinorbit=True,
        kgrid=(2, 1, 1),
        kpoints_crys=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        kweights_bgw=np.array([0.5, 0.5]),
        nbnd=6,
        n_occ=2,
        seed=303,
    )
    out_wfn = tmp_path / "WFN_soc.h5"
    res = qe_save_to_wfn_h5(save_dir, out_wfn, verify_norm=True, verbose=False)
    _assert_bgw_schema(out_wfn)
    assert res.coeffs_shape[1] == 2
    assert res.max_norm_err is not None and res.max_norm_err < 1e-13
    assert res.metadata.spinorbit is True

    with h5py.File(out_wfn, "r") as f:
        assert int(f["mf_header/kpoints/nspin"][()]) == 1
        assert int(f["mf_header/kpoints/nspinor"][()]) == 2
        np.testing.assert_array_equal(f["wfns/coeffs"][:], ref["expected_coeffs"])

    with WfnLoader(out_wfn, backend="eager", qe_schema=save_dir / "data-file-schema.xml") as loader:
        binding = loader.resolve_qe_symmetry()
        assert binding is not None
        assert loader.spinorbit is True
        assert loader.nspinor == 2
        psi = np.asarray(loader.load(bands=(0, 6), k="full_bz"))
        assert psi.shape[:3] == (2, 6, 2)
        # Verify spinor norms sum to 1 across both components
        norms = np.sum(np.abs(psi) ** 2, axis=(-2, -1))
        np.testing.assert_allclose(norms, 1.0, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. gamma_only half-G unfolding + real flavor=1
# ---------------------------------------------------------------------------

def test_gamma_only_half_g_unfolding_and_wfn_loader(tmp_path):
    save_dir = tmp_path / "gamma.save"
    ref = _write_synthetic_qe_save(
        save_dir,
        nspin=1,
        nspinor=1,
        gamma_only=True,
        nbnd=5,
        n_occ=2,
        seed=404,
    )
    out_wfn = tmp_path / "WFN_gamma.h5"
    res = qe_save_to_wfn_h5(save_dir, out_wfn, verify_norm=True, verbose=False)
    _assert_bgw_schema(out_wfn)
    assert res.max_norm_err is not None and res.max_norm_err < 1e-13

    with h5py.File(out_wfn, "r") as f:
        kgrid = f["mf_header/kpoints/kgrid"][:]
        np.testing.assert_array_equal(kgrid, [1, 1, 1])
        gvecs = f["wfns/gvecs"][:]
        coeffs = f["wfns/coeffs"][:]
        # G=(0,0,0) must be first and purely real
        np.testing.assert_array_equal(gvecs[0], [0, 0, 0])
        np.testing.assert_array_equal(coeffs[:, 0, 0, 1], np.zeros(5))
        # Exact conjugate symmetry c(-G) = c*(G) for every G
        g_to_idx = {tuple(int(x) for x in row): i for i, row in enumerate(gvecs)}
        for i, row in enumerate(gvecs):
            neg = tuple(-int(x) for x in row)
            assert neg in g_to_idx, f"Missing -G={neg} for G={row}"
            j = g_to_idx[neg]
            np.testing.assert_allclose(coeffs[:, 0, j, 0], coeffs[:, 0, i, 0], atol=1e-15)
            np.testing.assert_allclose(coeffs[:, 0, j, 1], -coeffs[:, 0, i, 1], atol=1e-15)
        # Full-sphere norm == 1.0
        norms = np.sum(coeffs[:, 0, :, :] ** 2, axis=(-2, -1))
        np.testing.assert_allclose(norms, 1.0, atol=1e-13)
        np.testing.assert_array_equal(coeffs, ref["expected_coeffs"])

    # Round-trip through WfnLoader
    with WfnLoader(out_wfn, backend="eager") as loader:
        assert loader.nkpts == 1
        assert loader.nbands == 5
        psi = np.asarray(loader.load(bands=(0, 5), k="ibz"))
        np.testing.assert_allclose(np.sum(np.abs(psi) ** 2, axis=(-2, -1)), 1.0, atol=1e-13)


def test_real_flavor_requires_origin_inversion_and_orthonormalizes(tmp_path):
    # Without inversion -> refused
    no_inv_dir = tmp_path / "noinv.save"
    _write_synthetic_qe_save(no_inv_dir, gamma_only=True, nbnd=4, n_occ=2, seed=405)
    with pytest.raises(ValueError, match="inversion symmetry about the origin"):
        qe_save_to_wfn_h5(no_inv_dir, tmp_path / "bad_real.h5", real_or_complex=1, verbose=False)

    # With inversion about the origin -> succeeds and produces orthonormal flavor=1 WFN.h5
    # Generate genuinely inversion-symmetric states: c_b(G) = exp(i*phi_b) * r_b(G) with r_b real
    # (even/odd parity under G -> -G; in gamma_only, c(-G)=c*(G) + c(-G)=c(G) => c(G) real,
    # and we test a complex k-point fixture with arbitrary global phases + a 2-fold degeneracy!)
    inv_dir = tmp_path / "inv.save"
    syms = [
        (np.eye(3, dtype=np.int32), np.zeros(3), False),
        (-np.eye(3, dtype=np.int32), np.zeros(3), False),
    ]
    _write_synthetic_qe_save(
        inv_dir,
        gamma_only=False,
        kgrid=(1, 1, 1),
        kpoints_crys=np.array([[0.0, 0.0, 0.0]]),
        kweights_bgw=np.array([1.0]),
        symmetries=syms,
        nbnd=4,
        n_occ=2,
        seed=406,
    )
    # Replace wfc1.hdf5 bands with orthonormal real basis rotated by arbitrary complex phases
    # (matching genuine eigenstates of an inversion-symmetric Hamiltonian)
    rng = np.random.default_rng(407)
    with h5py.File(inv_dir / "wfc1.hdf5", "r+") as fw:
        igwx = int(fw["MillerIndices"].shape[0])
        q_real, _ = np.linalg.qr(rng.standard_normal((igwx, 4)))
        phases = np.exp(1j * np.array([0.3, 1.1, 1.9, 2.5]))
        # Make bands 1 & 2 mix via a complex unitary inside a 2-fold degenerate subspace
        u2 = np.array([[1.0, 1j], [1j, 1.0]]) / math.sqrt(2.0)
        c = (q_real * phases[None, :]).T  # (4, igwx)
        c[1:3] = u2 @ c[1:3]
        evc_ri = np.empty((4, 2 * igwx), dtype=np.float64)
        evc_ri[:, 0::2] = c.real
        evc_ri[:, 1::2] = c.imag
        fw["evc"][...] = evc_ri
    # Set bands 1 & 2 degenerate in XML so real_wfng Gram-Schmidt spans the 2D subspace
    xml_path = inv_dir / "data-file-schema.xml"
    xml_txt = xml_path.read_text(encoding="utf-8")
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_txt)
    for ev_el in root.iter():
        if ev_el.tag.endswith("eigenvalues"):
            ev_el.text = _fmt_vec([-0.5, -0.1, -0.1, 0.4])
    xml_path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")

    out_real = tmp_path / "WFN_real.h5"
    res = qe_save_to_wfn_h5(
        inv_dir, out_real, real_or_complex=1, verify_norm=True, verbose=False,
    )
    _assert_bgw_schema(out_real)
    assert res.coeffs_shape[-1] == 1
    assert res.max_norm_err is not None and res.max_norm_err < 1e-12
    with h5py.File(out_real, "r") as f:
        assert int(f["mf_header/flavor"][()]) == 1
        c_out = f["wfns/coeffs"][:, 0, :, 0]
        gram = c_out @ c_out.T
        np.testing.assert_allclose(gram, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Shifted k-grids, nonsymmorphic symmetries, cell_symmetry, hybrid XML
# ---------------------------------------------------------------------------

def test_shifted_kgrid_nonsymmorphic_symmetries_and_hybrid_metadata(tmp_path):
    save_dir = tmp_path / "hse_hex.save"
    # Intentionally put identity at index 1 to verify identity-first swapping,
    # and include a nonsymmorphic screw with ft = (0, -0.5, 0) -> tnp = (0, +pi, 0).
    rot_screw = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.int32)
    syms = [
        (rot_screw, np.array([0.0, -0.5, 0.0]), False),
        (np.eye(3, dtype=np.int32), np.zeros(3), False),
    ]
    _write_synthetic_qe_save(
        save_dir,
        kgrid=(4, 4, 2),
        kshift_int=(1, 0, 1),
        kpoints_crys=np.array([[0.125, 0.0, 0.25], [0.375, 0.25, 0.25]]),
        kweights_bgw=np.array([0.5, 0.5]),
        symmetries=syms,
        ibrav=4,
        hybrid=True,
        assume_isolated="2D",
        write_charge_density=False,  # exercises ggen fallback when charge-density.hdf5 is absent
        seed=505,
    )
    out_wfn = tmp_path / "WFN_hse.h5"
    res = qe_save_to_wfn_h5(
        save_dir, out_wfn, verify_norm=True, require_charge_density=False, verbose=False,
    )
    _assert_bgw_schema(out_wfn)

    meta = res.metadata
    assert meta.functional == "HSE"
    assert "hybrid" in meta.xc_extensions
    assert meta.hybrid is not None
    assert meta.hybrid.nq == (2, 2, 2)
    assert math.isclose(meta.hybrid.ecutfock_ry, 40.0)
    assert math.isclose(meta.hybrid.exx_fraction, 0.25)
    assert meta.hybrid.screening_parameter is not None
    assert math.isclose(meta.hybrid.screening_parameter, 0.106)
    assert meta.assume_isolated == "2D"

    mf = read_mf_header(out_wfn)
    assert int(mf.cell_symmetry) == 1  # ibrav=4 -> hexagonal
    assert int(mf.ntran) == 2
    np.testing.assert_array_equal(mf.kgrid, [4, 4, 2])
    np.testing.assert_allclose(mf.shift, [0.5, 0.0, 0.5], atol=1e-15)
    # Identity swapped to index 0, screw at index 1 with exact +pi wrap
    np.testing.assert_array_equal(mf.sym_matrices[0], np.eye(3, dtype=np.int32))
    np.testing.assert_array_equal(mf.sym_matrices[1], rot_screw)
    np.testing.assert_allclose(mf.translations[0], [0.0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(mf.translations[1], [0.0, math.pi, 0.0], atol=1e-14)

    # CLI kgrid & kshift override
    out_ov = tmp_path / "WFN_ov.h5"
    qe_save_to_wfn_h5(
        save_dir,
        out_ov,
        kgrid=(3, 3, 1),
        kshift=(0.25, 0.25, 0.0),
        require_charge_density=False,
        verbose=False,
    )
    mf_ov = read_mf_header(out_ov)
    np.testing.assert_array_equal(mf_ov.kgrid, [3, 3, 1])
    np.testing.assert_allclose(mf_ov.shift, [0.25, 0.25, 0.0], atol=1e-15)


# ---------------------------------------------------------------------------
# 6. Exact mf_header parity against real committed pw2bgw+wfn2hdf fixtures
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fixture_name", ["fixture", "fixture_na"])
def test_exact_mf_header_parity_against_committed_bgw_fixtures(fixture_name):
    fixture_dir = Path(__file__).resolve().parents[1] / "hsuite" / fixture_name
    ref_wfn = fixture_dir / "WFN.h5"
    assert ref_wfn.is_file()

    meta = parse_qe_save(fixture_dir)
    gcomp = build_gspace_components(
        meta.fft_grid, meta.bvec, meta.blat, meta.ecutrho, expected_ng=meta.ngm_xml,
    )

    with h5py.File(ref_wfn, "r") as f:
        mh = f["mf_header"]
        assert meta.flavor == int(mh["flavor"][()])
        assert meta.nspin == int(mh["kpoints/nspin"][()])
        assert meta.nspinor == int(mh["kpoints/nspinor"][()])
        assert meta.nrk == int(mh["kpoints/nrk"][()])
        assert meta.mnband == int(mh["kpoints/mnband"][()])
        assert math.isclose(meta.ecutwfc, float(mh["kpoints/ecutwfc"][()]), rel_tol=0, abs_tol=1e-14)
        np.testing.assert_array_equal(meta.kgrid, mh["kpoints/kgrid"][:])
        np.testing.assert_allclose(meta.shift, mh["kpoints/shift"][:], atol=1e-14)
        np.testing.assert_array_equal(meta.ifmin, mh["kpoints/ifmin"][:])
        np.testing.assert_array_equal(meta.ifmax, mh["kpoints/ifmax"][:])
        np.testing.assert_allclose(meta.w, mh["kpoints/w"][:], atol=1e-14)
        np.testing.assert_allclose(meta.rk, mh["kpoints/rk"][:], atol=1e-14)
        np.testing.assert_allclose(meta.el, mh["kpoints/el"][:], atol=1e-13)
        np.testing.assert_allclose(meta.occ, mh["kpoints/occ"][:], atol=1e-14)

        assert gcomp.shape[0] == int(mh["gspace/ng"][()])
        assert math.isclose(meta.ecutrho, float(mh["gspace/ecutrho"][()]), rel_tol=0, abs_tol=1e-14)
        np.testing.assert_array_equal(meta.fft_grid, mh["gspace/FFTgrid"][:])
        assert set(map(tuple, gcomp.tolist())) == set(map(tuple, mh["gspace/components"][:].tolist()))

        assert meta.ntran == int(mh["symmetry/ntran"][()])
        assert meta.cell_symmetry == int(mh["symmetry/cell_symmetry"][()])
        np.testing.assert_array_equal(meta.mtrx, mh["symmetry/mtrx"][:])
        np.testing.assert_allclose(meta.tnp, mh["symmetry/tnp"][:], atol=1e-13)

        assert math.isclose(meta.celvol, float(mh["crystal/celvol"][()]), rel_tol=1e-13)
        assert math.isclose(meta.recvol, float(mh["crystal/recvol"][()]), rel_tol=1e-13)
        assert math.isclose(meta.alat, float(mh["crystal/alat"][()]), rel_tol=1e-14)
        assert math.isclose(meta.blat, float(mh["crystal/blat"][()]), rel_tol=1e-14)
        assert meta.nat == int(mh["crystal/nat"][()])
        np.testing.assert_allclose(meta.avec, mh["crystal/avec"][:], atol=1e-14)
        np.testing.assert_allclose(meta.bvec, mh["crystal/bvec"][:], atol=1e-14)
        np.testing.assert_allclose(meta.adot, mh["crystal/adot"][:], atol=1e-12)
        np.testing.assert_allclose(meta.bdot, mh["crystal/bdot"][:], atol=1e-13)
        np.testing.assert_array_equal(meta.atyp, mh["crystal/atyp"][:])
        np.testing.assert_allclose(meta.apos, mh["crystal/apos"][:], atol=1e-14)


# ---------------------------------------------------------------------------
# 7. Helper edge cases & refusals
# ---------------------------------------------------------------------------

def test_helpers_and_refusals(tmp_path):
    assert atomic_number("Mo") == 42
    assert atomic_number("Fe1") == 26
    assert atomic_number("Ni_up") == 28
    assert atomic_number("O2") == 8
    assert atomic_number("Og") == 118
    with pytest.raises(ValueError):
        atomic_number("123")

    # Exact pw2bgw tnp wrap
    tnp = qe_ft_to_bgw_tnp(np.eye(3, dtype=np.int32), np.array([-0.5, 0.5, 1.25]))
    np.testing.assert_allclose(tnp, [math.pi, math.pi, 0.5 * math.pi], atol=1e-14)

    # USPP / PAW refusal
    uspp_dir = tmp_path / "uspp.save"
    _write_synthetic_qe_save(uspp_dir, uspp=True, nbnd=3, n_occ=1, seed=702)
    with pytest.raises(ValueError, match="USPP"):
        parse_qe_save(uspp_dir)

    paw_dir = tmp_path / "paw.save"
    _write_synthetic_qe_save(paw_dir, paw=True, nbnd=3, n_occ=1, seed=703)
    with pytest.raises(ValueError, match="PAW"):
        parse_qe_save(paw_dir)

    # Broken normalization caught by --verify-norm
    bad_norm_dir = tmp_path / "badnorm.save"
    _write_synthetic_qe_save(bad_norm_dir, nbnd=3, n_occ=1, seed=704)
    with h5py.File(bad_norm_dir / "wfc1.hdf5", "r+") as f:
        f["evc"][0, :] *= 2.0
    with pytest.raises(ValueError, match="normalization check failed"):
        qe_save_to_wfn_h5(bad_norm_dir, tmp_path / "badnorm.h5", verify_norm=True, verbose=False)
    assert not (tmp_path / "badnorm.h5").exists()

    # Duplicate +-G in gamma_only half-sphere refused
    with pytest.raises(ValueError, match="already contains inverted"):
        unfold_gamma_only_gvecs(
            np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int32),
            np.eye(3, dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# 8. Legacy QE Fortran unformatted binary (.dat) full support & parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case,kwargs",
    [
        ("nonmag", dict(nspin=1, nspinor=1, nbnd=7, n_occ=2, seed=801)),
        ("lsda", dict(nspin=2, nspinor=1, nbnd=5, n_occ=2, seed=802)),
        ("soc", dict(nspin=1, nspinor=2, spinorbit=True, nbnd=6, n_occ=4, seed=803)),
        ("gamma_gfortran", dict(gamma_only=True, nbnd=5, n_occ=2, fortran_true=1, seed=804)),
        ("gamma_nvfortran", dict(gamma_only=True, nbnd=5, n_occ=2, fortran_true=-1, seed=805)),
    ],
)
def test_legacy_fortran_dat_full_parity_vs_hdf5(tmp_path, case, kwargs):
    """Bit-exact parity between QE ``.dat`` and ``.hdf5`` across nspin=1/2, SOC, and gamma_only."""
    h5_dir = tmp_path / f"{case}_h5.save"
    dat_dir = tmp_path / f"{case}_dat.save"
    h5_kwargs = {k: v for k, v in kwargs.items() if k != "fortran_true"}
    _write_synthetic_qe_save(h5_dir, fmt="hdf5", **h5_kwargs)
    _write_synthetic_qe_save(dat_dir, fmt="dat", **kwargs)

    out_h5 = tmp_path / f"{case}_from_h5.h5"
    out_dat = tmp_path / f"{case}_from_dat.h5"
    res_h5 = qe_save_to_wfn_h5(h5_dir, out_h5, chunk_mb=0.001, verify_norm=True, verbose=False)
    res_dat = qe_save_to_wfn_h5(dat_dir, out_dat, chunk_mb=0.001, verify_norm=True, verbose=False)

    assert res_h5.save_format == "hdf5"
    assert res_dat.save_format == "dat"
    assert res_dat.max_norm_err is not None and res_dat.max_norm_err < 1e-12
    _assert_bgw_schema(out_dat)

    with h5py.File(out_h5, "r") as fa, h5py.File(out_dat, "r") as fb:
        ds_a, ds_b = [], []
        fa.visititems(lambda n, o: ds_a.append(n) if isinstance(o, h5py.Dataset) else None)
        fb.visititems(lambda n, o: ds_b.append(n) if isinstance(o, h5py.Dataset) else None)
        assert sorted(ds_a) == sorted(ds_b)
        for name in ds_a:
            np.testing.assert_array_equal(fa[name][()], fb[name][()], err_msg=f"mismatch in {name}")

    # Verify WfnLoader reads .dat-converted WFN.h5 cleanly for nspin=1 cases
    if kwargs.get("nspin", 1) == 1:
        with WfnLoader(str(out_dat)) as wfn:
            psi = np.asarray(wfn.load(bands=(0, 3), k="ibz"))
            assert np.all(np.isfinite(psi))


# ---------------------------------------------------------------------------
# 9. Upfront preflight diagnostics (XML, charge-density, wfc*, NaN, zero-norm)
# ---------------------------------------------------------------------------

def test_preflight_automatic_discovery_and_actionable_diagnostics(tmp_path):
    # Auto-discovery of arbitrary nrk * nspin wfc* files
    kpts = np.array([[i / 5.0, 0.0, 0.0] for i in range(5)], dtype=np.float64)
    auto_dir = tmp_path / "auto_lsda.save"
    _write_synthetic_qe_save(auto_dir, nspin=2, kpoints_crys=kpts, nbnd=4, n_occ=2, seed=901)
    rep = preflight_qe_save(auto_dir)
    assert isinstance(rep, PreflightReport)
    assert rep.save_format == "hdf5"
    assert rep.nrk == 5 and rep.nspin == 2 and rep.n_wfc_files == 10

    # 1. Missing save_dir / missing XML / 0-byte XML / truncated malformed XML
    with pytest.raises(FileNotFoundError, match="does not exist"):
        preflight_qe_save(tmp_path / "nope.save")

    no_xml = tmp_path / "no_xml.save"
    no_xml.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing data-file-schema.xml"):
        preflight_qe_save(no_xml)

    empty_xml = tmp_path / "empty_xml.save"
    empty_xml.mkdir()
    (empty_xml / "data-file-schema.xml").write_bytes(b"")
    with pytest.raises(ValueError, match="empty \\(0 B\\)"):
        preflight_qe_save(empty_xml)

    bad_xml = tmp_path / "bad_xml.save"
    bad_xml.mkdir()
    (bad_xml / "data-file-schema.xml").write_text("<qes:espresso><output>", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed or truncated QE XML"):
        preflight_qe_save(bad_xml)

    # 2. Missing / 0-byte / missing-MillerIndices / truncated charge-density
    cd_miss = tmp_path / "cd_miss.save"
    _write_synthetic_qe_save(cd_miss, write_charge_density=False, nbnd=3, n_occ=1, seed=902)
    with pytest.raises(FileNotFoundError, match="Missing QE charge-density"):
        preflight_qe_save(cd_miss)

    cd_zero = tmp_path / "cd_zero.save"
    _write_synthetic_qe_save(cd_zero, nbnd=3, n_occ=1, seed=903)
    (cd_zero / "charge-density.hdf5").write_bytes(b"")
    with pytest.raises(ValueError, match="empty \\(0 B\\)"):
        preflight_qe_save(cd_zero)

    cd_nomill = tmp_path / "cd_nomill.save"
    _write_synthetic_qe_save(cd_nomill, nbnd=3, n_occ=1, seed=904)
    with h5py.File(cd_nomill / "charge-density.hdf5", "w") as f:
        f.create_dataset("rhotot_g", data=np.zeros(4))
    with pytest.raises(ValueError, match="MillerIndices"):
        preflight_qe_save(cd_nomill)

    cd_trunc = tmp_path / "cd_trunc.save"
    _write_synthetic_qe_save(cd_trunc, fmt="dat", nbnd=3, n_occ=1, seed=905)
    cd_p = cd_trunc / "charge-density.dat"
    cd_p.write_bytes(cd_p.read_bytes()[:-32])
    with pytest.raises(ValueError, match="truncated charge-density.dat"):
        preflight_qe_save(cd_trunc)

    # 3. Missing / 0-byte / truncated wfc* (.hdf5 & .dat) & mixed formats
    wfc_miss = tmp_path / "wfc_miss.save"
    _write_synthetic_qe_save(wfc_miss, nbnd=3, n_occ=1, seed=906)
    (wfc_miss / "wfc2.hdf5").unlink()
    with pytest.raises(ValueError, match="1/2 wavefunction file checks failed"):
        preflight_qe_save(wfc_miss)

    wfc_zero = tmp_path / "wfc_zero.save"
    _write_synthetic_qe_save(wfc_zero, nbnd=3, n_occ=1, seed=907)
    (wfc_zero / "wfc1.hdf5").write_bytes(b"")
    with pytest.raises(ValueError, match="empty \\(0 B\\)"):
        preflight_qe_save(wfc_zero)

    wfc_dat_trunc = tmp_path / "wfc_dat_trunc.save"
    _write_synthetic_qe_save(wfc_dat_trunc, fmt="dat", nbnd=4, n_occ=1, seed=908)
    wp = wfc_dat_trunc / "wfc1.dat"
    wp.write_bytes(wp.read_bytes()[:-64])
    with pytest.raises(ValueError, match="truncated wfc .dat file"):
        preflight_qe_save(wfc_dat_trunc)

    wfc_mixed = tmp_path / "wfc_mixed.save"
    _write_synthetic_qe_save(wfc_mixed, fmt="hdf5", nbnd=3, n_occ=1, seed=909)
    tmp_dat_src = tmp_path / "wfc_mixed_src.save"
    _write_synthetic_qe_save(tmp_dat_src, fmt="dat", nbnd=3, n_occ=1, seed=909)
    (wfc_mixed / "wfc2.hdf5").unlink()
    (wfc_mixed / "wfc2.dat").write_bytes((tmp_dat_src / "wfc2.dat").read_bytes())
    with pytest.raises(ValueError, match="Mixed QE wavefunction formats"):
        preflight_qe_save(wfc_mixed)

    # 4. NaN/Inf detection (even without --verify-norm!) and zero-norm detection
    nan_dir = tmp_path / "nan.save"
    _write_synthetic_qe_save(nan_dir, nbnd=3, n_occ=1, seed=910)
    with h5py.File(nan_dir / "wfc1.hdf5", "r+") as f:
        f["evc"][1, 0] = np.nan
    out_nan = tmp_path / "nan.h5"
    with pytest.raises(ValueError, match="Non-finite \\(NaN/Inf\\)"):
        qe_save_to_wfn_h5(nan_dir, out_nan, verify_norm=False, verbose=False)
    assert not out_nan.exists()

    zero_dir = tmp_path / "zero_band.save"
    _write_synthetic_qe_save(zero_dir, nbnd=3, n_occ=1, seed=911)
    with h5py.File(zero_dir / "wfc1.hdf5", "r+") as f:
        f["evc"][2, :] = 0.0
    out_zero = tmp_path / "zero_band.h5"
    with pytest.raises(ValueError, match="Zero-norm wavefunction band"):
        qe_save_to_wfn_h5(zero_dir, out_zero, verify_norm=True, verbose=False)
    assert not out_zero.exists()


# ---------------------------------------------------------------------------
# 10. Retired backends refusal & MPI collective error agreement
# ---------------------------------------------------------------------------

def test_retired_backends_refused_and_mpi_error_agreement(tmp_path, monkeypatch):
    """Retired backends refuse loudly; MPI worker & commit failures agree across ranks."""
    import file_io.qe2wfn as qmod

    save_dir = tmp_path / "mpi_err.save"
    _write_synthetic_qe_save(save_dir, fmt="dat", nspin=1, nspinor=2, spinorbit=True, nbnd=7, n_occ=4, seed=1001)

    for retired in ("slabio", "h5py-mpio", "h5py-serial"):
        with pytest.raises(ValueError, match="retired"):
            qe_save_to_wfn_h5(save_dir, tmp_path / f"ret_{retired}.h5", backend=retired, verbose=False)

    # Bit-exact parity between band-slab O_DIRECT (workers=1, default chunk) and per-k fallback (chunk_mb=0.0001)
    ref_h5 = tmp_path / "ref_direct.h5"
    perk_h5 = tmp_path / "perk_direct.h5"
    r1 = qe_save_to_wfn_h5(save_dir, ref_h5, verify_norm=True, verbose=False)
    r2 = qe_save_to_wfn_h5(save_dir, perk_h5, chunk_mb=0.0001, verify_norm=True, verbose=False)
    assert r1.backend == "posix-direct" and r1.save_format == "dat"
    assert r2.backend == "posix-direct"
    with h5py.File(ref_h5, "r") as fa, h5py.File(perk_h5, "r") as fb:
        ds_a = []
        fa.visititems(lambda n, o: ds_a.append(n) if isinstance(o, h5py.Dataset) else None)
        for name in ds_a:
            assert np.array_equal(fa[name][()], fb[name][()]), f"mismatch on {name}"

    # Simulated 2-rank MPI comm: rank 1 raises OSError in worker -> rank 0 sees agreed error & unlinks tmp!
    class _FakeRank0Comm:
        def __init__(self, remote_worker_err=None):
            self._remote_worker_err = remote_worker_err
            self.bcast_calls = 0
            self.allgather_calls = 0

        def Get_rank(self):
            return 0

        def Get_size(self):
            return 2

        def bcast(self, obj, root=0):
            self.bcast_calls += 1
            return obj

        def allgather(self, obj):
            self.allgather_calls += 1
            if self._remote_worker_err is not None and (obj is None or isinstance(obj, tuple)):
                return [obj, self._remote_worker_err]
            return [obj, obj]

        def gather(self, obj, root=0):
            return [obj, []]

        def Barrier(self):
            return None

    out_worker_fail = tmp_path / "worker_fail.h5"
    comm_wf = _FakeRank0Comm(remote_worker_err=(1, "OSError", "simulated EIO on rank 1"))
    with pytest.raises(RuntimeError, match="MPI rank 1 failed"):
        qe_save_to_wfn_h5(save_dir, out_worker_fail, comm=comm_wf, verbose=False)
    assert not out_worker_fail.exists()
    assert not list(tmp_path.glob(".worker_fail.h5.qe2wfn.*.tmp"))

    # Rank-0 commit failure (os.replace raises OSError) still broadcasts commit_err to peers!
    out_commit_fail = tmp_path / "commit_fail.h5"
    comm_cf = _FakeRank0Comm()
    real_replace = os.replace

    def _boom_replace(src, dst):
        if Path(dst) == out_commit_fail:
            raise OSError("simulated ENOSPC on os.replace")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated ENOSPC"):
        qe_save_to_wfn_h5(save_dir, out_commit_fail, comm=comm_cf, verbose=False)
    assert comm_cf.bcast_calls == 2  # phase-1 bcast + phase-3 commit-error bcast!
    assert not out_commit_fail.exists()
    assert not list(tmp_path.glob(".commit_fail.h5.qe2wfn.*.tmp"))


# ---------------------------------------------------------------------------
# 11. Redirect-safe progress bar, --log-file, and --quiet
# ---------------------------------------------------------------------------

def test_progress_output_redirect_tty_logfile_and_quiet(tmp_path, capsys, monkeypatch):
    save_dir = tmp_path / "prog.save"
    _write_synthetic_qe_save(save_dir, nbnd=10, n_occ=2, seed=1101)
    log_path = tmp_path / "qe2wfn.log"

    # Non-TTY stdout (redirected) + --log-file: ZERO '\r' characters!
    out_wfn = tmp_path / "prog.h5"
    rc = main([
        "--save-dir", str(save_dir),
        "--out", str(out_wfn),
        "--backend", "posix-direct",
        "--chunk-mb", "0.0001",
        "--verify-norm",
        "--log-file", str(log_path),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "\r" not in captured
    assert "[qe2wfn]" in captured and "DONE" in captured and "max|norm-1|=" in captured
    log_txt = log_path.read_text(encoding="utf-8")
    assert "\r" not in log_txt and "DONE" in log_txt and "100%" in log_txt

    # --quiet suppresses stdout completely
    out_q = tmp_path / "prog_q.h5"
    rc_q = main([
        "--save-dir", str(save_dir),
        "--out", str(out_q),
        "--backend", "posix-direct",
        "--quiet",
    ])
    assert rc_q == 0
    assert capsys.readouterr().out == ""

    # Simulated TTY emits in-place '\r' bar and finishes cleanly with '\n'
    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_tty = _FakeTTY()
    monkeypatch.setattr(sys, "stdout", fake_tty)
    with _ProgressReporter(
        enabled=True, total_items=10, item_label="bands", total_bytes=1024 * 1024,
    ) as rep:
        rep.update(5, force=True)
        rep.update(10, force=True)
    tty_out = fake_tty.getvalue()
    assert "\r" in tty_out and "50%" in tty_out and "100%" in tty_out and tty_out.endswith("\n")


# ---------------------------------------------------------------------------
# 12. Memory-safety guards: auto chunk_mb clamp & real_wfng multiplet blocks
# ---------------------------------------------------------------------------

def test_auto_chunk_mb_memavailable_clamp_and_real_wfng_band_blocks(monkeypatch):
    import file_io.qe2wfn as qmod

    # Explicit user override is always honored verbatim.
    assert qmod._local_auto_chunk_mb(512.0, mpi_size=64) == 512.0
    assert qmod._local_auto_chunk_mb(32.0, mpi_size=1) == 32.0

    # Ample node RAM (256 GiB) -> stays at DEFAULT_CHUNK_MB (256 MiB).
    monkeypatch.setattr(qmod, "_read_mem_available_mb", lambda: 256.0 * 1024.0)
    monkeypatch.setattr(qmod, "_estimate_local_ranks", lambda n: n)
    assert qmod._local_auto_chunk_mb(None, mpi_size=4) == 256.0
    assert qmod._local_auto_chunk_mb(None, mpi_size=128) == 256.0

    # Dense 128-rank node with 64 GiB RAM -> auto-clamped to 65536 / (6*128) = 85.33 MiB.
    monkeypatch.setattr(qmod, "_read_mem_available_mb", lambda: 64.0 * 1024.0)
    clamped = qmod._local_auto_chunk_mb(None, mpi_size=128)
    assert abs(clamped - (65536.0 / (6.0 * 128.0))) < 1e-9

    # Tiny RAM -> floored cleanly at 16 MiB.
    monkeypatch.setattr(qmod, "_read_mem_available_mb", lambda: 2048.0)
    assert qmod._local_auto_chunk_mb(None, mpi_size=64) == 16.0

    # _real_wfng_band_blocks never splits degenerate multiplets (|dE| <= 1e-5 Ry).
    el = np.array([0.0, 0.5, 0.5 + 1e-7, 0.5 + 2e-7, 1.0, 1.0 + 1e-7, 2.0], dtype=np.float64)
    blocks = qmod._real_wfng_band_blocks(el, blk_bands=2)
    # Groups are [0,1), [1,4) (width 3 > cap 2, kept atomic!), [4,6), [6,7).
    assert blocks == [(0, 1), (1, 4), (4, 6), (6, 7)]

    # Streaming by degeneracy blocks produces bit-exact output vs full _real_wfng_k.
    rng = np.random.default_rng(1202)
    wfc_c = rng.standard_normal((el.size, 31, 2))
    # Enforce inversion-safe real/imag norms on each band
    norms = np.sqrt(np.sum(wfc_c * wfc_c, axis=(1, 2), keepdims=True))
    wfc_c /= norms
    ref_r = qmod._real_wfng_k(el, wfc_c)
    streamed_r = np.empty_like(ref_r)
    for b0, b1 in blocks:
        streamed_r[b0:b1] = qmod._real_wfng_k(el[b0:b1], wfc_c[b0:b1])
    assert np.array_equal(ref_r, streamed_r)


# ---------------------------------------------------------------------------
# 13. posix-direct backend (O_DIRECT aligned HDF5 + --workers multiprocessing)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "tag,kwargs",
    [
        ("nonmag_h5_unaligned", dict(nbnd=11, n_occ=2, nspin=1, nspinor=1, fmt="hdf5", seed=1301)),
        ("lsda_h5", dict(nbnd=7, n_occ=2, nspin=2, nspinor=1, fmt="hdf5", seed=1302)),
        ("soc_dat", dict(nbnd=9, n_occ=2, nspin=1, nspinor=2, fmt="dat", seed=1303)),
        ("gamma_unfold_h5", dict(nbnd=8, n_occ=2, gamma_only=True, fmt="hdf5", seed=1304)),
    ],
)
def test_posix_direct_workers_bit_exact_and_wfn_loader(tmp_path, tag, kwargs):
    from wfn_loader import WfnLoader

    save_dir = tmp_path / f"{tag}.save"
    _write_synthetic_qe_save(save_dir, **kwargs)

    ref_h5 = tmp_path / f"{tag}_ref.h5"
    got_h5 = tmp_path / f"{tag}_direct.h5"

    qe_save_to_wfn_h5(
        save_dir, ref_h5, backend="posix-direct", workers=1, verify_norm=True, verbose=False,
    )
    res = qe_save_to_wfn_h5(
        save_dir,
        got_h5,
        backend="auto",
        workers=4,
        verify_norm=True,
        verbose=False,
    )
    assert res.backend == "posix-direct"
    assert res.mpi_size == 4
    assert res.max_norm_err is not None and res.max_norm_err < 1e-12
    _assert_bgw_schema(got_h5)

    with h5py.File(ref_h5, "r") as fr, h5py.File(got_h5, "r") as fg:
        ds_names: list[str] = []
        fr.visititems(lambda n, o: ds_names.append(n) if isinstance(o, h5py.Dataset) else None)
        for name in ds_names:
            assert np.array_equal(fr[name][()], fg[name][()]), f"Mismatch on {name}"

    if kwargs.get("nspin", 1) == 1:
        with WfnLoader(str(got_h5)) as wfn:
            psi = np.asarray(wfn.load(bands=(0, 3), k="ibz"))
            assert np.all(np.isfinite(psi))

    # Also verify non-finite input in a posix-direct worker aborts cleanly before committing.
    if tag == "nonmag_h5_unaligned":
        bad_save = tmp_path / "bad_direct.save"
        _write_synthetic_qe_save(bad_save, nbnd=6, n_occ=2, seed=1399)
        with h5py.File(bad_save / "wfc1.hdf5", "r+") as f:
            f["evc"][3, 0] = np.nan
        bad_out = tmp_path / "bad_direct_out.h5"
        with pytest.raises(ValueError, match="Non-finite"):
            qe_save_to_wfn_h5(bad_save, bad_out, workers=3, verbose=False)
        assert not bad_out.exists()


# ---------------------------------------------------------------------------
# 14. Hardening: Slurm batch-shell SLURM_NTASKS, copy_schema refresh, Berry-phase,
#     anti-unitary origin inversion, and DFT+U / t_rev / kgrid=0 notices
# ---------------------------------------------------------------------------

def test_slurm_batch_shell_launcher_world_size_and_workers(tmp_path, monkeypatch):
    """SLURM_NTASKS without SLURM_PROCID (batch shell, no srun) must not block --workers N."""
    import file_io.qe2wfn as qmod

    for k in ("PMI_SIZE", "PMIX_SIZE", "PALS_LOCAL_SIZE", "OMPI_COMM_WORLD_SIZE",
              "SLURM_STEP_NUM_TASKS", "SLURM_STEP_ID", "SLURM_PROCID", "SLURM_NTASKS"):
        monkeypatch.delenv(k, raising=False)

    # Plain Slurm batch script (#SBATCH -n 4, no srun): SLURM_NTASKS=4 (even with SLURM_PROCID=0)
    # without numeric SLURM_STEP_ID / SLURM_STEP_NUM_TASKS -> world=1
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.setenv("SLURM_PROCID", "0")
    assert qmod._launcher_world_size() == 1
    monkeypatch.setenv("SLURM_STEP_ID", "batch")
    assert qmod._launcher_world_size() == 1
    monkeypatch.setenv("SLURM_STEP_ID", "4294967294")  # SLURM_BATCH_SCRIPT (0xfffffffe)
    assert qmod._launcher_world_size() == 1

    save_dir = tmp_path / "batch_slurm.save"
    _write_synthetic_qe_save(save_dir, nbnd=6, n_occ=2, seed=1401)
    out_h5 = tmp_path / "WFN_batch.h5"
    res = qe_save_to_wfn_h5(save_dir, out_h5, workers=2, verify_norm=True, verbose=False)
    assert res.backend == "posix-direct"
    assert res.mpi_size == 2

    # Active srun step (numeric SLURM_STEP_ID + SLURM_PROCID + SLURM_NTASKS=4) -> world=4
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    assert qmod._launcher_world_size() == 4
    with pytest.raises(RuntimeError, match="Cannot combine --workers"):
        qe_save_to_wfn_h5(save_dir, tmp_path / "WFN_bad.h5", workers=2, verbose=False)


def test_hardening_refusals_copy_schema_refresh_and_notices(tmp_path, capsys):
    # 1. Berry-phase electric field safely refused
    berry_dir = tmp_path / "berry.save"
    _write_synthetic_qe_save(berry_dir, nbnd=4, n_occ=2, seed=1402)
    xml_p = berry_dir / "data-file-schema.xml"
    xml_p.write_text(
        xml_p.read_text(encoding="utf-8").replace(
            "</input>",
            "  <electric_field><electric_potential>Berry_Phase</electric_potential></electric_field>\n  </input>",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Berry-phase finite electric field"):
        parse_qe_save(berry_dir)

    # 2. Anti-unitary -I (time_reversal=true) must NOT satisfy real_or_complex=1 origin inversion
    tr_inv_dir = tmp_path / "tr_inv.save"
    syms_tr = [
        (np.eye(3, dtype=np.int32), np.zeros(3), False),
        (-np.eye(3, dtype=np.int32), np.zeros(3), True),
    ]
    _write_synthetic_qe_save(tr_inv_dir, symmetries=syms_tr, nbnd=4, n_occ=2, seed=1403)
    with pytest.raises(ValueError, match="unitary inversion symmetry"):
        parse_qe_save(tr_inv_dir, real_or_complex=1)

    # 3. --copy-schema refreshes stale data-file-schema.xml atomically
    stale_dst = tmp_path / "out_dir"
    stale_dst.mkdir()
    (stale_dst / "data-file-schema.xml").write_text("<stale/>", encoding="utf-8")

    # 4. DFT+U + t_rev + kgrid=0 emit clear informative notes in banner
    dftu_dir = tmp_path / "dftu_trev.save"
    _write_synthetic_qe_save(dftu_dir, symmetries=syms_tr, nbnd=4, n_occ=2, seed=1404)
    dftu_xml = dftu_dir / "data-file-schema.xml"
    txt = dftu_xml.read_text(encoding="utf-8")
    txt = txt.replace(
        "<functional>PBE</functional>",
        "<functional>PBE</functional>\n      <dftU new_format=\"true\"><lda_plus_u_kind>0</lda_plus_u_kind></dftU>",
    )
    # Remove monkhorst_pack tag to simulate explicit K_POINTS crystal list -> kgrid=[0, 0, 0]
    import re as _re
    txt = _re.sub(r"<monkhorst_pack[^>]*>.*?</monkhorst_pack>", "", txt)
    dftu_xml.write_text(txt, encoding="utf-8")

    qe_save_to_wfn_h5(
        dftu_dir,
        stale_dst / "WFN_dftu.h5",
        copy_schema=True,
        verify_norm=True,
        verbose=True,
    )
    out = capsys.readouterr().out
    assert "DFT+U" in out
    assert "WFN.h5 only" in out
    assert "time-reversal (t_rev=true)" in out
    assert "kgrid=[0, 0, 0]" in out
    # Stale schema was atomically overwritten with fresh XML
    assert (stale_dst / "data-file-schema.xml").read_text(encoding="utf-8") == dftu_xml.read_text(encoding="utf-8")


def test_qe2wfn_zero_flag_defaults_save_dir_autodetect_and_auto_workers(tmp_path, monkeypatch, capsys):
    """Zero-flag qe2wfn defaults --out WFN.h5, auto-detects sole *.save/, and auto-selects workers."""
    import os
    import types
    import file_io.qe2wfn as qmod

    for k in ("PMI_SIZE", "PMIX_SIZE", "PALS_LOCAL_SIZE", "OMPI_COMM_WORLD_SIZE",
              "SLURM_STEP_NUM_TASKS", "SLURM_STEP_ID", "SLURM_PROCID", "SLURM_NTASKS"):
        monkeypatch.delenv(k, raising=False)

    # Parser defaults: --workers is None (auto), --verify-norm and --copy-schema are True,
    # and the retired single-engine --backend flag is hidden from --help.
    parsed_default = qmod.build_parser().parse_args([])
    assert parsed_default.workers is None
    assert parsed_default.verify_norm is True
    assert parsed_default.copy_schema is True
    assert "--backend" not in qmod.build_parser().format_help()
    assert qmod.build_parser().parse_args(["--no-verify-norm"]).verify_norm is False

    # 1. Zero *.save/ directories -> clean refusal
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.chdir(empty_dir)
    with pytest.raises(SystemExit) as exc0:
        qmod.resolve_qe2wfn_args(qmod.build_parser(), [])
    assert exc0.value.code == 2
    err0 = capsys.readouterr().err
    assert "--save-dir" in err0 and "lorrax.in" in err0

    # 2. Sole *.save/ directory -> auto-detected, --out defaults to WFN.h5, --workers auto-selected
    one_dir = tmp_path / "sole"
    one_dir.mkdir()
    save_dir = one_dir / "si.save"
    _write_synthetic_qe_save(save_dir, nbnd=6, n_occ=2, seed=1501)
    monkeypatch.chdir(one_dir)

    resolved = qmod.resolve_qe2wfn_args(qmod.build_parser(), [])
    expected_auto = min(16, os.cpu_count() or 1)
    assert resolved.save_dir == "si.save"
    assert resolved.out == "WFN.h5"
    assert resolved.workers == expected_auto
    assert resolved.verify_norm is True
    assert resolved.copy_schema is True

    # Default qe_save_to_wfn_h5 verifies unit norm without needing verify_norm=True
    bad_norm_dir = tmp_path / "bad_default_norm.save"
    _write_synthetic_qe_save(bad_norm_dir, nbnd=4, n_occ=2, seed=1509)
    with h5py.File(bad_norm_dir / "wfc1.hdf5", "r+") as f:
        f["evc"][1, :] *= 2.0
    with pytest.raises(ValueError, match="normalization check failed"):
        qe_save_to_wfn_h5(bad_norm_dir, tmp_path / "bad_default_norm.h5", verbose=False)
    assert not (tmp_path / "bad_default_norm.h5").exists()

    # Explicit --workers overrides auto; MPI launcher env or multi-rank comm selects 1 worker
    assert qmod.resolve_qe2wfn_args(qmod.build_parser(), ["--workers", "3"]).workers == 3
    monkeypatch.setenv("PMI_SIZE", "4")
    assert qmod.resolve_qe2wfn_args(qmod.build_parser(), []).workers == 1
    monkeypatch.delenv("PMI_SIZE", raising=False)
    assert qmod._auto_workers(comm=types.SimpleNamespace(Get_size=lambda: 4)) == 1

    # End-to-end zero-flag main([]) writes WFN.h5 cleanly
    assert main(["--quiet"]) == 0
    assert (one_dir / "WFN.h5").is_file()
    _assert_bgw_schema(one_dir / "WFN.h5")

    # 3. Multiple *.save/ directories -> clean refusal listing candidates; explicit --save-dir works
    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    (multi_dir / "alpha.save").mkdir()
    (multi_dir / "beta.save").mkdir()
    monkeypatch.chdir(multi_dir)
    with pytest.raises(SystemExit) as excm:
        qmod.resolve_qe2wfn_args(qmod.build_parser(), [])
    assert excm.value.code == 2
    errm = capsys.readouterr().err
    assert "alpha.save" in errm and "beta.save" in errm
    explicit_res = qmod.resolve_qe2wfn_args(qmod.build_parser(), ["--save-dir", "beta.save"])
    assert explicit_res.save_dir == "beta.save" and explicit_res.out == "WFN.h5"


