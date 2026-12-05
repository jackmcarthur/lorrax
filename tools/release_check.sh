#!/bin/bash
# release_check.sh — one command reproducing the pre-push bar.
#
# Login-node checks (always run; python3 3.7 is enough — the suites are the
# AST gates, which run via their __main__ runners without jax):
#   1-7. the seven login AST lint suites (tools/lint): test_layering,
#        test_crossfile_requests, test_env_registry, test_env_grammar,
#        test_fft_shardmap_context, test_no_raw_device_put,
#        test_no_replicated_nb2
#   8.   pyflakes F821 (undefined name) / F823 (undefined local) / syntax check
#        over all modified/added .py files in $BASE_REF..HEAD (graceful skip
#        warning if pyflakes is absent on both python3 and .venv/bin/python)
#   9.   tools/gen_input_reference.py drift check (the tool refuses on key
#        drift vs gw_config._DEFAULTS; a content diff vs the committed
#        docs/input_reference.md also fails — regenerate and commit).
#        The pre-run file is restored either way: the check never mutates
#        the tree.
#   10.  origin-delta blob scan: no blob > 1 MB introduced since $BASE_REF
#   11.  secrets grep over the added lines of the $BASE_REF..HEAD diff
#   12.  git status cleanliness (porcelain empty — no uncommitted work)
#
# --with-allocation additionally submits the fastloop mini-deck chain in
# check mode (sbatch, 1 dev job) and waits for its verdict.  Exit codes of
# the fastloop runner: 0 pass | 1 parity drift | 2 stage failure | 3 refusal.
#
# Exit: 0 = every check passed; 1 = at least one failed.  A one-line-per-
# check summary always prints at the end.
#
# Env overrides:
#   RC_BASE_REF          delta base (default origin/main)
#   RC_PYFLAKES_PYTHON   python binary to run pyflakes (auto-detects python3 / .venv)
#   RC_FASTLOOP_SBATCH   fastloop script (default: the sandbox copy)
#   RC_FASTLOOP_TIMEOUT  seconds to wait for the fastloop job (default 3600)

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

BASE_REF="${RC_BASE_REF:-origin/main}"
FASTLOOP_SBATCH="${RC_FASTLOOP_SBATCH:-/scratch2/08271/jackmc/lorrax_sandbox/fastloop/run_fastloop.sbatch}"
FASTLOOP_TIMEOUT="${RC_FASTLOOP_TIMEOUT:-3600}"
WITH_ALLOCATION=0
for arg in "$@"; do
  case "$arg" in
    --with-allocation) WITH_ALLOCATION=1 ;;
    -h|--help) sed -n '2,33p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $arg (only --with-allocation)"; exit 1 ;;
  esac
done

# A missing delta base makes both scanners see empty pipelines. Refuse before
# running them so an unavailable remote ref cannot masquerade as a clean diff.
if ! git rev-parse --verify --quiet "${BASE_REF}^{commit}" >/dev/null; then
  printf 'release_check: delta base %s is not a commit; set RC_BASE_REF to an available commit/ref\n' "$BASE_REF" >&2
  exit 1
fi

NAMES=()
VERDICTS=()
FAILED=0
record() {  # record <name> <rc> [detail]
  NAMES+=("$1")
  if [ "$2" -eq 0 ]; then VERDICTS+=("PASS${3:+ ($3)}")
  else VERDICTS+=("FAIL${3:+ — $3}"); FAILED=1; fi
}

# --- 1-7. the seven login AST lint suites (tools/lint) ---------------------------------------
for t in test_layering test_crossfile_requests test_env_registry \
         test_env_grammar test_fft_shardmap_context \
         test_no_raw_device_put test_no_replicated_nb2; do
  out=$(python3 "tools/lint/$t.py" 2>&1); rc=$?
  tail_line=$(printf '%s\n' "$out" | tail -1)
  if [ "$rc" -eq 0 ]; then
    record "$t" 0
  else
    record "$t" "$rc" "$tail_line"
    printf '%s\n' "$out" | tail -20
  fi
done

# --- 8. pyflakes F821/F823/syntax check over changed .py files ($BASE_REF..HEAD) -------------
PYFLAKES_PY=""
for cand in "${RC_PYFLAKES_PYTHON:-}" python3 "$REPO/.venv/bin/python" \
            "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}"; do
  [ -n "$cand" ] || continue
  if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
    if "$cand" -m pyflakes --version >/dev/null 2>&1; then
      PYFLAKES_PY="$cand"
      break
    fi
  fi
done

if [ -z "$PYFLAKES_PY" ]; then
  printf '[release_check] WARNING: pyflakes not installed on python3 or .venv/bin/python — skipping F821/F823 check\n' >&2
  record "pyflakes F821/F823 ($BASE_REF..HEAD)" 0 "skipped — pyflakes not installed"
else
  pf_out=$("$PYFLAKES_PY" - "$BASE_REF" <<'PY' 2>&1
import collections
import subprocess
import sys
from pathlib import Path
from pyflakes import api as pf_api, messages as pf_msg

base_ref = sys.argv[1]
changed = [
    f
    for f in subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{base_ref}..HEAD", "--", "*.py"],
        text=True,
    ).splitlines()
    if f and Path(f).is_file()
]

if not changed:
    print("0 changed .py files")
    raise SystemExit(0)

class _Collector:
    def __init__(self):
        self.items = []  # (code, lineno, col, text)
    def unexpectedError(self, filename, msg):
        self.items.append(("E999", 0, 0, str(msg)))
    def syntaxError(self, filename, msg, lineno, offset, text):
        self.items.append(("E999", lineno or 0, offset or 0, f"SyntaxError: {msg}"))
    def flake(self, message):
        if isinstance(message, (pf_msg.UndefinedName, pf_msg.UndefinedExport)):
            code = "F821"
        elif isinstance(message, pf_msg.UndefinedLocal):
            code = "F823"
        else:
            return
        body = message.message % message.message_args
        self.items.append((code, message.lineno, message.col, body))

def _scan(code_str, fname):
    rep = _Collector()
    pf_api.check(code_str, fname, reporter=rep)
    return rep.items

new_hits = []
preexisting = 0
for rel in changed:
    cur_items = _scan(Path(rel).read_text(encoding="utf-8", errors="replace"), rel)
    if not cur_items:
        continue
    base_res = subprocess.run(["git", "show", f"{base_ref}:{rel}"], capture_output=True, text=True)
    base_items = _scan(base_res.stdout, rel) if base_res.returncode == 0 else []
    base_counts = collections.Counter((code, body) for code, _, _, body in base_items)
    for code, lineno, col, body in cur_items:
        if code != "E999" and base_counts[(code, body)] > 0:
            base_counts[(code, body)] -= 1
            preexisting += 1
        else:
            new_hits.append(f"{rel}:{lineno}:{col}: [{code}] {body}")

if new_hits:
    for line in new_hits:
        print(line)
    print(f"{len(new_hits)} new F821/F823/syntax hit(s) across {len(changed)} changed .py files")
    raise SystemExit(1)

note = f"{len(changed)} files" + (f", {preexisting} pre-existing in base" if preexisting else "")
print(note)
raise SystemExit(0)
PY
  ); pf_rc=$?
  pf_tail=$(printf '%s\n' "$pf_out" | tail -1)
  if [ "$pf_rc" -eq 0 ]; then
    record "pyflakes F821/F823 ($BASE_REF..HEAD)" 0 "$pf_tail"
  else
    record "pyflakes F821/F823 ($BASE_REF..HEAD)" "$pf_rc" "$pf_tail"
    printf '%s\n' "$pf_out" | head -30
  fi
fi

# --- 9. input-reference drift ---------------------------------------------
REF_DOC="docs/input_reference.md"
SAVED=$(mktemp); cp "$REF_DOC" "$SAVED"
gen_out=$(python3 tools/gen_input_reference.py 2>&1); gen_rc=$?
if [ "$gen_rc" -ne 0 ]; then
  record "input_reference drift" 1 "generator refused (key drift): ${gen_out}"
elif ! git diff --quiet -- "$REF_DOC"; then
  record "input_reference drift" 1 \
    "regenerated $REF_DOC differs from the committed one — rerun tools/gen_input_reference.py and commit"
  git --no-pager diff --stat -- "$REF_DOC"
else
  record "input_reference drift" 0
fi
cp "$SAVED" "$REF_DOC"; rm -f "$SAVED"   # never mutate the tree

# --- 10. origin-delta blob scan (> 1 MB) ----------------------------------
big=$(git rev-list --objects "$BASE_REF"..HEAD 2>/dev/null \
      | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
      | awk '$1=="blob" && $3>1048576 {printf "%.1fMB %s\n", $3/1048576, $4}')
if [ -z "$big" ]; then
  record "blob scan ($BASE_REF..HEAD, >1MB)" 0
else
  record "blob scan ($BASE_REF..HEAD, >1MB)" 1 "$(printf '%s' "$big" | wc -l | tr -d ' ') blob(s)"
  printf '%s\n' "$big"
fi

# --- 11. secrets grep over the added lines of the delta -------------------
# Pattern set: private-key blocks, AWS/GitHub/GitLab/Slack/OpenAI-style
# tokens, and assignment-shaped credentials.
SECRET_RE='BEGIN (RSA|EC|OPENSSH|DSA|PGP) PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|glpat-[A-Za-z0-9_-]{20}|xox[baprs]-[A-Za-z0-9-]+|sk-[A-Za-z0-9]{40,}|(password|passwd|api_key|apikey|secret_key|auth_token|access_token)[[:space:]]*[=:][[:space:]]*["'"'"'][^"'"'"']{6,}'
hits=$(git diff "$BASE_REF"..HEAD | grep -E '^\+[^+]' | grep -cEi "$SECRET_RE")
if [ "$hits" -eq 0 ]; then
  record "secrets grep ($BASE_REF..HEAD)" 0
else
  record "secrets grep ($BASE_REF..HEAD)" 1 "$hits added line(s) match — inspect before pushing"
  git diff "$BASE_REF"..HEAD | grep -E '^\+[^+]' | grep -Ei "$SECRET_RE" | head -5
fi

# --- 12. git status cleanliness -------------------------------------------
dirty=$(git status --porcelain)
if [ -z "$dirty" ]; then
  record "git status clean" 0
else
  record "git status clean" 1 "$(printf '%s\n' "$dirty" | wc -l | tr -d ' ') path(s) uncommitted"
  printf '%s\n' "$dirty" | head -10
fi

# --- optional: fastloop check-mode on an allocation -----------------------
if [ "$WITH_ALLOCATION" -eq 1 ]; then
  if [ ! -f "$FASTLOOP_SBATCH" ]; then
    record "fastloop check" 1 "sbatch script not found: $FASTLOOP_SBATCH"
  else
    # sbatch --parsable prints the job id as its last line.
    jid=$(FASTLOOP_MODE=check sbatch --parsable "$FASTLOOP_SBATCH" 2>&1 | tail -1)
    case "$jid" in
      *[!0-9]*|"")
        record "fastloop check" 1 "sbatch failed: $jid" ;;
      *)
        echo "[release_check] fastloop check job $jid submitted; waiting (cap ${FASTLOOP_TIMEOUT}s)..."
        waited=0
        while squeue -h -j "$jid" 2>/dev/null | grep -q .; do
          sleep 30; waited=$((waited + 30))
          if [ "$waited" -ge "$FASTLOOP_TIMEOUT" ]; then break; fi
        done
        flout="$(dirname "$FASTLOOP_SBATCH")/work/fastloop.$jid.out"
        if squeue -h -j "$jid" 2>/dev/null | grep -q .; then
          record "fastloop check (job $jid)" 1 "still running after ${FASTLOOP_TIMEOUT}s — read $flout"
        elif [ ! -f "$flout" ]; then
          record "fastloop check (job $jid)" 1 "no output file at $flout"
        else
          flrc=$(grep -o '\[fastloop rc=[0-9]*\]' "$flout" | tail -1 | grep -o '[0-9]*')
          record "fastloop check (job $jid)" "${flrc:-1}" \
            "runner rc=${flrc:-unknown} (0 pass|1 drift|2 stage|3 refusal) — $flout"
        fi ;;
    esac
  fi
fi

# --- summary ---------------------------------------------------------------
echo
echo "=== release_check summary ($(git rev-parse --short HEAD) vs $BASE_REF) ==="
i=0
while [ "$i" -lt "${#NAMES[@]}" ]; do
  printf '  %-42s %s\n' "${NAMES[$i]}" "${VERDICTS[$i]}"
  i=$((i + 1))
done
if [ "$FAILED" -eq 0 ]; then
  echo "=== ALL CHECKS PASSED ==="
else
  echo "=== AT LEAST ONE CHECK FAILED (exit 1) ==="
fi
exit "$FAILED"
