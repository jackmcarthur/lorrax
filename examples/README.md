# Examples

Worked calculations from DFT through GW and BSE alongside the matching BerkeleyGW inputs. Each example uses unified `lorrax.in` decks (TOML syntax; `lorrax.toml` is also accepted as an alias) recording the key physics parameters while relying on LORRAX defaults for the rest (see [GW keywords](../manual/docs/drivers/gw/keywords.md) and the [input reference](../docs/input_reference.md)).

| Example | System | Highlights |
|---|---|---|
| [`Si_soc/`](Si_soc/README.md) | Bulk Si, spin–orbit (two-component spinors) | QE → BerkeleyGW and LORRAX side by side: G₀W₀ (`hl_ppm`), QP bands, BSE |
| [`MoS2_SOC_2026/`](MoS2_SOC_2026/README.md) | Monolayer MoS₂, two-component SOC | Pinned 2026 BerkeleyGW workshop overlay → parallel GW, BSE, exciton bands, and validation |
