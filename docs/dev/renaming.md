# Renaming a name across LORRAX

**The rule.** Renaming a public identifier, a deck key or value, a CLI flag, or
an HDF5 group, dataset or attribute goes through the retirement registries
below (centrally `src/runtime/renames.py`, plus the section-local tables in
`src/common/deck_toml.py`, `src/gw/downfold_config.py`, and
`src/bse/bse_deck.py`) and the sweep below. Never through an ad-hoc `sed`.

**Inputs are not aliased** (owner, 2026-10-21). An old deck key, deck value or
command-line flag refuses with one line, "`old` is now `new`" (or "`old` was
removed: ..."), and the user edits the deck or the command line. The table is
the hint table for those lines. **Names on disk stay readable**: an HDF5
dataset, a schema string or a run-directory suffix inside an existing restart
is data, not input, so it is read under its old spelling with one NOTE
(`renamed_name`).

First used for the shared-pole W model, which became the tangential W model,
then for the BerkeleyGW names of the BSE keys (both 2026-10-21).

## The table

`src/runtime/renames.py` lives in `runtime`, the bottom layer, so every
package may import it. It holds:

| table | key | read by | old spelling |
|---|---|---|---|
| `DECK_KEYS` | `(deck, old key)` | `gw_config.read_lorrax_input`, `td_config.parse_td_deck`, before any other check | refuses |
| `DECK_VALUES` | `(deck, new key, old value)` | the same readers, and `coerce_bispinor_gw_mode` | refuses |
| `CLI_FLAGS` | `(driver module or "*", "--old")` | `runtime.read_verbose_switches`, which every driver runs at start-up, before its parser | refuses |
| `CLI_VALUES` | `(driver module or "*", "--flag", old value)` | `runtime.renames.check_cli_argv` (via `runtime.read_verbose_switches`) | refuses |
| `CONSOLE_SCRIPT_PROGRAMS` | console script name (e.g. `lorrax-gw`, `lorrax-bse`) | `runtime.renames.main_program` | maps console scripts to canonical driver module names so `CLI_FLAGS` and `CLI_VALUES` refuse identically |
| `DISK_NAMES` | old name | readers of HDF5 datasets, header schemas and run-directory suffixes (`disk_name`, `disk_names`, `run_dir_entry`, `suffix_pattern`) | read, one NOTE |
| `FROZEN` | spelling kept on purpose | nothing: it documents what the sweep must not change | — |

A row's value is the new name, or a `Rename(new, note)` whose note is appended
to the refusal. `Rename("", note)` marks a removed name; the note says why or
what to use. A `CLI_FLAGS` row whose new name does not start with `--` names a
deck key: the setting moved from the command line into the deck, and the
refusal says "`--n-val` is now deck key `number_val_bands_fine`".

### All four retirement registries

`src/runtime/renames.py` covers GW/TD INI deck keys and values, CLI flags and
values, console scripts, and on-disk HDF5/run-directory names. Three parser
modules also own section-local retirement tables — check all four when auditing
or retiring a key:

| registry | scope | enforcement |
|---|---|---|
| `src/runtime/renames.py` | GW/TD deck keys & values (`DECK_KEYS`, `DECK_VALUES`), CLI flags/values, `DISK_NAMES`, `FROZEN` | `gw_config.read_lorrax_input`, `td_config.parse_td_deck`, `runtime.read_verbose_switches` |
| `src/common/deck_toml.py` | TOML 1.0 retired tables & keys (`_RETIRED_TABLES`, `_RETIRED_{SYSTEM,GW,INTERP_POINTS,BSE,BSEMAT,QE2WFN,DOWNFOLD}_KEYS`, e.g. `[gw] write_zeta_file` → `write_zeta`) | `deck_toml._check_retired_keys` during TOML parse |
| `src/gw/downfold_config.py` | Downfold retired keys (`plan`, `linalg`, `n_val`/`n_cond`) | `GATE downfold_retired_{plan,linalg,n_val}` |
| `src/bse/bse_deck.py` | BSE retired route keys & solver values (`RETIRED_KEYS`, `RETIRED_SOLVER_VALUES`) | `refuse_retired_keys`, `refuse_retired_solver` (`GATE bse_retired_key`) |

## Tools

- `ruplacer` 0.10 (find and replace across a tree; `--preserve-case` covers
  snake_case, CamelCase, mixedCase, SCREAMING_CASE, kebab-case, Train-Case),
  `ripgrep` and `fd`. Release binaries, checksums verified, into `~/.local/bin`:
  `your-tools/ruplacer` v0.10.0 (`x86_64-unknown-linux-gnu`),
  `BurntSushi/ripgrep` 15.2.0 and `sharkdp/fd` v10.5.0 (`x86_64-unknown-linux-musl`).
  `cargo install ruplacer` works too.
- Run `git mv` for renamed file paths, then invoke `ruplacer` directly over
  tracked files selected by git pathspecs — excluding `manual/`,
  `UPGRADE_NOTES.md`, `src/runtime/renames.py`, and this page.

## Procedure

1. **Inventory.** List every spelling and every file name (ripgrep reads stdin
   when no path is given, so always pass `.` in a script):

       rg -n -i 'old[-_ ]?name|oldname' . -g '!manual/**'
       fd -i 'old.?name'

   Sort the hits: deck keys and values, CLI flags, names on disk (HDF5
   datasets, schemas, run-directory names), GATE ids and log text, Python
   identifiers, prose. Anything that feeds a stored hash or a version tag a
   restart compares stays as it is: add it to `FROZEN`.
2. **Rows** in `src/runtime/renames.py` for every user-visible old
   spelling, so the old input refuses with the new name. A reader of a new kind
   of name calls the helpers there.
3. **Record the frozen hashes** before the sweep (for the tangential rename:
   `RECIPE_HASH`, `GATE_HASH`, `ORDERED_GATE_HASH`, `CHARGE4_*_GATE_HASH` and
   the version tags of `gw.tangential_recipe`).
4. **Sweep**, dry run first, then apply with `ruplacer` over tracked files
   (excluding `manual/`, `UPGRADE_NOTES.md`, `src/runtime/renames.py`, and
   `docs/dev/renaming.md`). Pairs are applied in order, so a longer name goes
   before any shorter name it contains:

       # dry run (inspect every replacement before writing)
       git ls-files -z -- . ':!manual' ':!UPGRADE_NOTES.md' ':!src/runtime/renames.py' ':!docs/dev/renaming.md' \
         | xargs -0 -n 1 ruplacer --preserve-case shared_poles tangential_poles
       # apply with --go (repeat for each pair in order)
       git ls-files -z -- . ':!manual' ':!UPGRADE_NOTES.md' ':!src/runtime/renames.py' ':!docs/dev/renaming.md' \
         | xargs -0 -n 1 ruplacer --go --preserve-case shared_poles tangential_poles

   Commit the sweep output alone, so it can be regenerated (step 7).
5. **By hand**: any remaining contexts outside the automated `ruplacer` sweep. Spaced
   spellings ("shared pole") are read in context: physics prose stays as it is.
   Restore any frozen text the sweep changed. Regenerate
   `docs/input_reference.md` (`python tools/gen_input_reference.py`) and add an
   `UPGRADE_NOTES.md` entry.
6. **Verify**:
   - the old spelling appears only in `renames.py`, `UPGRADE_NOTES.md`, this
     page and the `FROZEN` spellings (`rg -n -i 'old[-_ ]?name' . -g '!manual/**'`);
   - the frozen hashes are byte-identical to step 3;
   - the lint suites (`python tools/lint/test_*.py`, as `tools/release_check.sh`);
   - no new undefined names: `uvx pyflakes src services tools tests`, compared
     with the same run on `origin/main`;
   - the unit layer: `JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 pytest tests`;
   - **an old deck and an old run directory**, read by the new code, on a
     copy. A deck: `gw_config.read_lorrax_input(<old deck>)` refuses with the
     one-line "`old` is now `new`". A restart: the production entry point
     (for the tangential rename, `gw.tangential_recipe.tangential_restart_handle`,
     with `JAX_ENABLE_X64=1` and a CPU mesh) authenticates the old bundle.
     Done for the tangential rename on a Frontier ZnO run of 2026-10-16
     (`spx_ab/r2_plain`): the restart bundle's `shared_pole_member` and its
     `lorrax.shared-real-pole.v1` model authenticate, payload digest included,
     from `oneshot_shared_pole/`, used in place.
7. **Landing on a moved main.** Do not rebase the sweep commit: rerun step 4 on
   the new main, restore the `FROZEN` text the sweep changed (for the
   tangential rename, the one gate-table line in `gw/tangential_recipe.py`,
   "new shared-pole objects"), check the hashes, then cherry-pick the hand
   commit. Every other open branch that touches the renamed files needs the
   same sweep before it merges.

## The manual and the flowcharts

The external docs-site source tree has no git. Copy
`docs/ mkdocs.yml hooks/ figures_src/ CODE_CHANGES.md` into a scratch repo,
commit that snapshot, branch, and run the same `ruplacer --go` sweep there.
Then read the spaced spellings by hand and build with
`.venv/bin/mkdocs build --strict -f <copy>/mkdocs.yml`.
A renamed page keeps its old URL through `hooks/redirects.py` (`REDIRECTS`).
Apply the diff to the source when the code lands, then
`publish.sh --deploy`. `manual/` in this repo is that deploy's output, so it is
never swept here.

The external flowcharts repository takes the same `ruplacer --go` sweep,
excluding `REVISIONS_R3.md` for the revision logs. A spec whose visible
labels changed is re-rendered (`bash render/r.sh <ids>`).

## Gotchas met on the first run

- ruplacer's `-T/--type-not` globs match file basenames only, and the option
  swallows the arguments after it. Choose files with `git ls-files` pathspecs
  instead, as in step 4.
- Avoid running an untracked or tracked helper script that names the old
  spelling without excluding itself from the file list; bash reads a running
  script from disk.
- Words in a hashed table are data: "new shared-pole objects" in the gate
  table feeds `GATE_HASH`, so it stays.
- An old deck can also stop on a key retired some other way:
  `head_correction = no_local_fields` in the 2026-10-16 decks refuses on
  current main. A removal belongs in this table too, as `Rename("", note)`,
  so its refusal says what to use.
