#!/usr/bin/env python3
"""Plot monolayer MoS2 (SOC) bands, 30x30 BSE absorption, and finite-Q exciton bands."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#1f2a44"
BLUE = "#1d5fa7"
CRIMSON = "#c43c35"
SLATE = "#6b7894"
LIGHT = "#d9dee6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "IBM Plex Sans", "Arial"],
    "font.size": 10.5,
    "axes.edgecolor": NAVY,
    "axes.linewidth": 0.9,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "savefig.dpi": 240,
})


def load_bandstructure(path: Path):
    """Parse LORRAX bandstructure.dat -> (band_ids, kpts, path_dist, energies_ev)."""
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 7:
                rows.append((
                    int(parts[0]), int(parts[1]),
                    float(parts[2]), float(parts[3]), float(parts[4]),
                    float(parts[5]), float(parts[6]),
                ))
    arr = np.asarray(rows, dtype=np.float64)
    k_ids = np.unique(arr[:, 0].astype(int))
    b_ids = np.unique(arr[:, 1].astype(int))
    k_map = {int(k): i for i, k in enumerate(k_ids)}
    b_map = {int(b): i for i, b in enumerate(b_ids)}
    kpts = np.zeros((len(k_ids), 3))
    s_dist = np.zeros(len(k_ids))
    E = np.zeros((len(k_ids), len(b_ids)))
    for ki_raw, bi_raw, kx, ky, kz, s_val, e_ev in rows:
        ki, bi = k_map[ki_raw], b_map[bi_raw]
        kpts[ki] = (kx, ky, kz)
        s_dist[ki] = s_val
        E[ki, bi] = e_ev
    return b_ids, kpts, s_dist, E


def plot_bands(dft_path: Path | None, qp_path: Path, out_png: Path) -> None:
    b_qp, kpts, s, E_qp = load_bandstructure(qp_path)
    # bandstructure.dat is already VBM-aligned (energy_zero=VBM); verify VBM index
    vbm_candidates = np.where(E_qp.max(axis=0) <= 0.05)[0]
    i_vbm_q = int(vbm_candidates[-1]) if len(vbm_candidates) else 0
    Eq = E_qp - E_qp[:, i_vbm_q].max()

    ticks = [0]
    for tx, ty, tz in ((0.5, 0.0, 0.0), (1.0 / 3.0, 1.0 / 3.0, 0.0)):
        ticks.append(int(np.argmin(np.linalg.norm(kpts - np.array([tx, ty, tz]), axis=1))))
    ticks.append(len(s) - 1)
    coarse_mask = np.all(np.abs(kpts * 6.0 - np.round(kpts * 6.0)) < 1e-3, axis=1)

    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    if dft_path is not None and dft_path.is_file():
        _, _, _, E_dft = load_bandstructure(dft_path)
        vbm_d_cands = np.where(E_dft.max(axis=0) <= 0.05)[0]
        i_vbm_d = int(vbm_d_cands[-1]) if len(vbm_d_cands) else i_vbm_q
        Ed = E_dft - E_dft[:, i_vbm_d].max()
        for j in range(Ed.shape[1]):
            ax.plot(s, Ed[:, j], color="#8f9bb3", lw=1.1, ls="--",
                    label="DFT (PBE+SOC)" if j == 0 else None, zorder=1)
        ik = ticks[2]
        gap_d = Ed[ik, i_vbm_d + 1] - Ed[ik, i_vbm_d]
        gap_q = Eq[ik, i_vbm_q + 1] - Eq[ik, i_vbm_q]
        soc_d = (Ed[ik, i_vbm_d] - Ed[ik, i_vbm_d - 1]) * 1000.0
        soc_q = (Eq[ik, i_vbm_q] - Eq[ik, i_vbm_q - 1]) * 1000.0
        print(f"BANDS at K: DFT gap={gap_d:.3f} eV (VBM SOC={soc_d:.1f} meV) | "
              f"G0W0 gap={gap_q:.3f} eV (VBM SOC={soc_q:.1f} meV)")
    for j in range(Eq.shape[1]):
        ax.plot(s, Eq[:, j], color=BLUE, lw=1.55,
                label=r"LORRAX $G_0W_0$ (600 bands)" if j == 0 else None, zorder=2)
        if np.any(Eq[:, j] > -4.2) and np.any(Eq[:, j] < 5.2):
            ax.scatter(s[coarse_mask], Eq[coarse_mask, j], color=BLUE, s=15, zorder=3)

    for ti in ticks[1:-1]:
        ax.axvline(s[ti], color=LIGHT, lw=0.9, zorder=0)
    ax.axhline(0.0, color=LIGHT, lw=0.8, ls=":", zorder=0)
    ax.set_xticks([s[t] for t in ticks])
    ax.set_xticklabels([r"$\Gamma$", r"$\mathrm{M}$", r"$\mathrm{K}$", r"$\Gamma$"], fontsize=11)
    ax.set_xlim(s[0], s[-1])
    ax.set_ylim(-3.5, 4.8)
    ax.set_ylabel("Energy relative to VBM (eV)")
    ax.set_title(r"Monolayer $\mathrm{MoS}_2$ (SOC): DFT vs. $G_0W_0$ bands", fontsize=11.2, pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor=LIGHT,
              fontsize=8.8, loc="center left", bbox_to_anchor=(0.02, 0.51))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_absorption(eh_path: Path, noeh_path: Path | None, eig_path: Path | None, out_png: Path) -> None:
    eh = np.loadtxt(eh_path)
    # Haydock files carry matched Lorentzian independent-particle eps2 in column 4
    if "haydock" in eh_path.name and eh.shape[1] >= 4:
        w_noeh, eps2_noeh = eh[:, 0], eh[:, 3]
    elif noeh_path is not None and noeh_path.is_file():
        noeh = np.loadtxt(noeh_path)
        w_noeh, eps2_noeh = noeh[:, 0], noeh[:, 1]
    else:
        w_noeh, eps2_noeh = eh[:, 0], np.zeros_like(eh[:, 1])

    fig, ax = plt.subplots(figsize=(5.5, 4.1))
    ax.plot(w_noeh, eps2_noeh, color=SLATE, lw=1.35, ls="--", label="Independent particle (no e–h)")
    ax.plot(eh[:, 0], eh[:, 1], color=BLUE, lw=1.8, label=r"BSE ($30\times 30\times 1$, downfolded)")
    ax.fill_between(eh[:, 0], 0.0, eh[:, 1], color=BLUE, alpha=0.09)

    ymax = float(np.max(eh[(eh[:, 0] >= 1.4) & (eh[:, 0] <= 4.0), 1]))
    if eig_path is not None and eig_path.is_file():
        eigs = np.atleast_2d(np.loadtxt(eig_path))
        bright = eigs[eigs[:, 1] > 0.1 * eigs[:, 1].max()]
        # Group degenerate bright doublets (within 10 meV) to get distinct A and B peaks
        peaks = []
        for row in bright:
            if not peaks or (row[0] - peaks[-1][0]) > 0.02:
                peaks.append(row)
        if len(peaks) >= 1:
            eA = peaks[0][0]
            yA = float(np.interp(eA, eh[:, 0], eh[:, 1]))
            ax.axvline(eA, color=CRIMSON, lw=0.85, ls=":", alpha=0.8)
            ax.annotate(f"A ({eA:.2f} eV)", xy=(eA, yA), xytext=(eA - 0.56, yA + 0.10 * ymax),
                        fontsize=9.2, color=CRIMSON, fontweight="semibold",
                        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85))
        if len(peaks) >= 2:
            eB = peaks[1][0]
            yB = float(np.interp(eB, eh[:, 0], eh[:, 1]))
            ax.axvline(eB, color=CRIMSON, lw=0.85, ls=":", alpha=0.8)
            ax.annotate(f"B ({eB:.2f} eV)", xy=(eB, yB), xytext=(eB - 0.14, yB + 0.25 * ymax),
                        fontsize=9.2, color=CRIMSON, fontweight="semibold",
                        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85))
        # Annotate C peak (broad continuum/band-nesting peak around 2.8-3.6 eV)
        c_mask = (eh[:, 0] >= 2.75) & (eh[:, 0] <= 3.7)
        if np.any(c_mask):
            idx_c = int(np.argmax(eh[c_mask, 1]))
            eC = float(eh[c_mask, 0][idx_c])
            yC = float(eh[c_mask, 1][idx_c])
            ax.annotate(f"C ({eC:.2f} eV)", xy=(eC, yC), xytext=(eC + 0.18, yC * 0.96),
                        fontsize=9.2, color=NAVY, fontweight="semibold",
                        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85))

    ax.set_xlim(1.4, 4.2)
    ax.set_ylim(0.0, ymax * 1.18)
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(r"$\varepsilon_2(\omega)$ (arb. units)")
    ax.set_title(r"Monolayer $\mathrm{MoS}_2$ optical absorption ($30\times 30\times 1$ BSE)", fontsize=11.2, pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=9.0, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_exciton_bands(exb_path: Path, cont_path: Path, out_png: Path, out_pdf: Path | None = None) -> None:
    qpts_list, e_rows = [], []
    with exb_path.open(encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            qpts_list.append([float(parts[2]), float(parts[3]), float(parts[4])])
            # Column 5 is mode string ("gamma"/"interp"/"refit"); energies follow at col 6+
            e_start = 6 if not parts[5].replace(".", "", 1).replace("-", "", 1).isdigit() else 5
            e_rows.append([float(v) for v in parts[e_start:]])
    qpts = np.asarray(qpts_list, dtype=np.float64)
    e_cols = np.asarray(e_rows, dtype=np.float64)
    cont = np.loadtxt(cont_path)
    c_col = cont[:, -1]

    # |b1|=|b2| = 4*pi / (sqrt(3) * a) in A^-1 for a = 3.16429194 A
    b_mag = 4.0 * np.pi / (np.sqrt(3.0) * 3.16429194)
    B = b_mag * np.array([[1.0, 0.5, 0.0], [0.0, np.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 0.0]])
    q_norm = np.linalg.norm(qpts @ B.T, axis=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.3, 5.7), gridspec_kw={"height_ratios": [1.45, 1.0]})
    for j in range(min(e_cols.shape[1], 16)):
        ax1.plot(q_norm, e_cols[:, j], color=BLUE if j < 4 else "#7d8fa8",
                 lw=1.45 if j < 4 else 0.9, alpha=0.95 if j < 4 else 0.72)
    ax1.plot(q_norm, c_col, color=CRIMSON, lw=1.25, ls="--", label="IP continuum edge")
    ax1.set_xticks([q_norm[0], q_norm[-1]])
    ax1.set_xticklabels([r"$\Gamma$", r"$\mathrm{K}$"], fontsize=11)
    ax1.set_xlim(q_norm[0], q_norm[-1])
    ax1.set_ylim(2.05, max(float(c_col.max()) + 0.14, 3.12))
    ax1.set_ylabel("Exciton energy (eV)")
    ax1.set_title(r"$\mathrm{MoS}_2$ finite-$\mathbf{Q}$ exciton bands ($18\times 18\times 1$, downfolded)",
                  fontsize=10.8, pad=8)
    ax1.legend(frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=8.8, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    near = q_norm <= 0.02
    for j, col, lbl in (
        (0, SLATE, "State 1 (dark)"),
        (1, "#5c85b8", "State 2 (dark)"),
        (2, BLUE, "State 3 (T, parabolic)"),
        (3, CRIMSON, "State 4 (L, linear)"),
    ):
        if j < e_cols.shape[1]:
            ax2.plot(q_norm[near], (e_cols[near, j] - e_cols[0, j]) * 1000.0,
                     marker="o", ms=3.5, lw=1.5, color=col, label=lbl)
    ax2.set_xlabel(r"$|\mathbf{Q}|$ ($\mathrm{\AA}^{-1}$) along $\Gamma \to \mathrm{K}$")
    ax2.set_ylabel(r"$E_j(\mathbf{Q}) - E_j(\Gamma)$ (meV)")
    ax2.legend(frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=8.2, ncol=2, loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png)
    if out_pdf is not None:
        fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=Path("."), help="Top-level GW/bands run directory")
    ap.add_argument("--bse-dir", type=Path, default=None, help="BSE directory (defaults to <run-dir>/downfold)")
    ap.add_argument("--out-dir", type=Path, default=Path("plots"), help="Output figure directory")
    args = ap.parse_args()
    bse_dir = args.bse_dir or (args.run_dir / "downfold")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    qp = args.run_dir / "bandstructure_qp.dat"
    if not qp.is_file():
        qp = args.run_dir / "bandstructure.dat"
    dft = args.run_dir / "bandstructure_dft.dat"
    if qp.is_file():
        plot_bands(dft if dft.is_file() else None, qp, args.out_dir / "mos2_soc_bands.png")

    eh = bse_dir / "absorption_haydock_eh.dat"
    noeh = bse_dir / "absorption_noeh.dat"
    if not eh.is_file():
        eh = bse_dir / "absorption_eh.dat"
    eig = bse_dir / "eigenvalues_davidson.dat"
    if not eig.is_file():
        eig = bse_dir / "eigenvalues.dat"
    if eh.is_file():
        plot_absorption(eh, noeh if noeh.is_file() else None,
                        eig if eig.is_file() else None, args.out_dir / "mos2_soc_absorption.png")

    exb = bse_dir / "exciton_bands.dat"
    cont = bse_dir / "exciton_bands_continuum.dat"
    if exb.is_file() and cont.is_file():
        plot_exciton_bands(exb, cont, args.out_dir / "mos2_soc_exciton_bands.png",
                           args.out_dir / "mos2_soc_exciton_bands.pdf")


if __name__ == "__main__":
    main()
