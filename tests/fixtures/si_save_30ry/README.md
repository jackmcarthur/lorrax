# si_save_30ry — a QE `.save` for H-apply unit tests

Bulk Si (2 atoms, a = 5.43 Å fcc), PBE, `noncolin=false`, ecutwfc 30 Ry,
ecutrho 120 Ry, FFT grid 30³; SCF charge density on a 4×4×4 MP grid
(`charge-density.hdf5`), schema from the matching NSCF export
(`calculation=nscf`, nbnd 48), pseudo `Si.upf` (Hamann ONCVPSP, fully
relativistic; LORRAX averages the j channels at nspinor = 1).

Source: the 2026-10 Si CD-reference payload
(`lorrax_evidence_mirror/frontier_staging/payload_small/si_cdref/qe/export_qe_gpu_v1`),
the three files `CrystalData.from_qe_save` + `load_pseudopotentials` +
`build_dft_potentials` read.  No wavefunctions.

Consumer: `tests/unit/test_unit_high_band_response.py` builds V_scf from it
and the Hamiltonian at a LOWER cutoff (ecutwfc overridden to 12 Ry, ~190 PW per
k) so a dense diagonalization gives the complete basis cheaply.  Any Hermitian
H serves that test: both of its arms use the same H.
