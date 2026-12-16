Hands-on Session: Spin-Orbit Coupling (SOC) with LORRAX
=======================================================

This directory adds parallel fully relativistic LORRAX tracks (`lorrax.in` decks, parsed as TOML; scripts, and validation) to the 2026 BerkeleyGW workshop `6a-SOC` monolayer MoS₂ exercise.

The workshop grids (3 × 3 × 1 coarse → shifted 8 × 8 × 1 fine) are intentionally small for teaching, so fine-grid BSE onsets differ between codes (2.511 eV in LORRAX vs 1.592 eV in BerkeleyGW) due to coarse-to-fine kernel interpolation. On converged grids both agree closely; see the [MoS₂ SOC tutorial](https://jackmcarthur.github.io/lorrax/tutorials/mos2-soc/) for the 9 × 9 → 12 × 12 validation.

Quick start
-----------

1. Follow [README-LORRAX.md](README-LORRAX.md) to download the checksum-pinned workshop archive into a fresh working tree and run all stages.
2. See [perlmutter/README.md](perlmutter/README.md) for QE/BerkeleyGW modules and mean-field preparation.
3. For stage-by-stage walkthroughs and checks, read:
   - [GW (`2-gw/3-lorrax_fully_rel`)](2-gw/3-lorrax_fully_rel/README.md)
   - [BSE (`3-bse/3-lorrax_fully_rel`)](3-bse/3-lorrax_fully_rel/README.md)
   - [Exciton bands (`3-bse/3-lorrax_fully_rel/3-exciton-bands`)](3-bse/3-lorrax_fully_rel/3-exciton-bands/README.md) — 128 finite-Q levels along Γ–K on an 18 × 18 × 1 integration grid
4. Compare outputs against [results/README.md](results/README.md).
