"""psp/nscf_input.py — Parse NSCF input file.

Simple INI-style format (save_dir, nbnd and kgrid are required):

    [nscf]
    save_dir = path/to/QE.save
    nbnd = 100
    kgrid = 4 4 4
    nosym = false
    output = WFN.h5
    tol = 1e-8
    rho_from_wfn = false
    wfn_file = WFN_ref.h5

    # Pseudobands: fill high-energy spectrum with CJ-filtered stochastic vectors
    pseudobands = false
    pb_k = 6              # Galerkin block size per window
    pb_M_max = 1500       # Chebyshev order cap
    pb_F = 0.10           # window ratio (fallback geometric rule)
    pb_n_windows = 50     # target number of spectral windows (DOS-weighted)
"""
from __future__ import annotations

import configparser
import os
from dataclasses import dataclass


#: Keys an input file must name: no default stands in for them.
REQUIRED_KEYS = ("save_dir", "nbnd", "kgrid")


@dataclass
class NSCFInput:
    save_dir: str
    nbnd: int
    kgrid: tuple[int, int, int]
    nosym: bool = False
    output: str = "WFN.h5"
    tol: float = 1e-8
    rho_from_wfn: bool = False
    wfn_file: str = ""
    # Pseudobands
    pseudobands: bool = False
    pb_version: int = 2
    pb_k: int = 6
    pb_M_max: int = 1500
    pb_F: float = 0.10
    pb_n_windows: int = 50
    pb_n_prot: int = 0  # 0 = auto from crossover energy


def read_nscf_input(filename: str) -> NSCFInput:
    """Parse NSCF input file (``[nscf]`` INI or unified ``lorrax.toml``).  Paths resolve relative to file."""
    from common.deck_toml import DeckSectionView, extract_nscf_toml, is_toml_deck

    if is_toml_deck(filename):
        sec = DeckSectionView(extract_nscf_toml(filename))
    else:
        parser = configparser.ConfigParser()
        parser.read(filename)
        sec = parser["nscf"]
    input_dir = os.path.dirname(os.path.abspath(filename))

    def resolve(path):
        return path if os.path.isabs(path) else os.path.join(input_dir, path)

    missing = [f"{key} is required" for key in REQUIRED_KEYS if key not in sec]
    if missing:
        raise ValueError("\n".join(missing))
    kgrid = tuple(int(x) for x in str(sec.get("kgrid")).replace(",", " ").split())

    return NSCFInput(
        save_dir=resolve(sec.get("save_dir")),
        nbnd=sec.getint("nbnd"),
        kgrid=kgrid,
        nosym=sec.getboolean("nosym", False),
        output=resolve(sec.get("output", "WFN.h5")),
        tol=sec.getfloat("tol", 1e-8),
        rho_from_wfn=sec.getboolean("rho_from_wfn", False),
        wfn_file=resolve(sec.get("wfn_file", "")),
        pseudobands=sec.getboolean("pseudobands", False),
        pb_k=sec.getint("pb_k", 6),
        pb_M_max=sec.getint("pb_M_max", 1500),
        pb_F=sec.getfloat("pb_F", 0.10),
        pb_n_windows=sec.getint("pb_n_windows", 50),
        pb_version=sec.getint("pb_version", 2),
        pb_n_prot=sec.getint("pb_n_prot", 0),
    )
