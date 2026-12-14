#!/bin/bash
# release_check.sh — one command reproducing the pre-push bar.
#
# Login-node checks (always run — pure AST / static gates without jax):
#   1.   ALL login AST lint suites discovered under tools/lint/test_*.py
#        (including startup & compile hygiene gates)
#   2.   pyflakes F821 (undefined name) / F823 (undefined local) / syntax check
#        over all modified/added .py files in $BASE_REF..HEAD (fails closed if
#        pyflakes is absent unless --allow-no-pyflakes is passed)
#   3.   tools/gen_input_reference.py --check drift check (read-only; never
#        mutates docs/input_reference.md)
#   4.   origin-delta blob scan: no blob > 1 MB introduced since $BASE_REF
#   5.   secrets grep over the added lines of the $BASE_REF..HEAD diff
#   6.   personal HPC scratch/home path check over tracked src/, tools/,
#        config/, and services/*/src/
#   7.   git status cleanliness (porcelain empty — no uncommitted work)
#
# --with-allocation additionally submits the fastloop mini-deck chain in
# check mode (sbatch, 1 dev job) and waits for its verdict.  Exit codes of
# the fastloop runner: 0 pass | 1 parity drift | 2 stage failure | 3 refusal.
#
# Exit: 0 = every check passed; 1 = at least one failed.  A one-line-per-
# check summary always prints at the end.
#
# Env overrides:
#   LORRAX_PY            python binary for lint suites & generator (auto-detects venv / python3)
#   RC_BASE_REF          delta base (default origin/main)
#   RC_PYFLAKES_PYTHON   python binary to run pyflakes (auto-detects LORRAX_PY / python3 / .venv)
#   RC_FASTLOOP_SBATCH   path to fastloop sbatch script (required for --with-allocation)
#   RC_FASTLOOP_TIMEOUT  seconds to wait for the fastloop job (default 3600)

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

BASE_REF="${RC_BASE_REF:-origin/main}"
FASTLOOP_SBATCH="${RC_FASTLOOP_SBATCH:-}"
FASTLOOP_TIMEOUT="${RC_FASTLOOP_TIMEOUT:-3600}"
WITH_ALLOCATION=0
ALLOW_NO_PYFLAKES=0
for arg in "$@"; do
  case "$arg" in
    --with-allocation) WITH_ALLOCATION=1 ;;
    --allow-no-pyflakes) ALLOW_NO_PYFLAKES=1 ;;
    -h|--help) sed -n '2,31p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $arg (expected --with-allocation or --allow-no-pyflakes)"; exit 1 ;;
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

# Resolve Python for AST lint suites & input_reference generator:
# prefer explicit $LORRAX_PY, then a python3 on PATH with pytest+numpy
# (e.g. PATH-prepended venv), then $REPO/.venv/bin/python or $VIRTUAL_ENV,
# falling back cleanly to bare python3.
LINT_PY=""
if [ -n "${LORRAX_PY:-}" ]; then
  LINT_PY="$LORRAX_PY"
else
  for cand in python3 "$REPO/.venv/bin/python" "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}"; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
      if "$cand" -c "import pytest, numpy" >/dev/null 2>&1; then
        LINT_PY="$cand"
        break
      fi
    fi
  done
  LINT_PY="${LINT_PY:-python3}"
fi

# Pin checkout-local src/ and services/*/src ahead of any editable venv install.
LINT_PYTHONPATH="$REPO/src"
for svc_src in "$REPO"/services/*/src; do
  [ -d "$svc_src" ] && LINT_PYTHONPATH="${LINT_PYTHONPATH}:${svc_src}"
done
if [ -n "${PYTHONPATH:-}" ]; then
  LINT_PYTHONPATH="${LINT_PYTHONPATH}:${PYTHONPATH}"
fi

# --- 1. all login AST lint suites (tools/lint/test_*.py) ------------------------------------
LINT_SUITES=()
for f in "$REPO"/tools/lint/test_*.py; do
  [ -f "$f" ] && LINT_SUITES+=("$f")
done
if [ "${#LINT_SUITES[@]}" -eq 0 ]; then
  record "tools/lint discovery" 1 "no tools/lint/test_*.py suites found"
fi
for f in "${LINT_SUITES[@]}"; do
  t="$(basename "$f" .py)"
  out=$(PYTHONPATH="$LINT_PYTHONPATH" "$LINT_PY" "$f" 2>&1); rc=$?
  tail_line=$(printf '%s\n' "$out" | tail -1)
  if [ "$rc" -eq 0 ]; then
    record "$t" 0
  else
    record "$t" "$rc" "$tail_line"
    printf '%s\n' "$out" | tail -20
  fi
done

# --- 2. pyflakes F821/F823/syntax check over changed .py files ($BASE_REF..HEAD) -------------
PYFLAKES_PY=""
for cand in "${RC_PYFLAKES_PYTHON:-}" "${LORRAX_PY:-}" "$LINT_PY" python3 \
            "$REPO/.venv/bin/python" "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}"; do
  [ -n "$cand" ] || continue
  if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
    if "$cand" -m pyflakes --version >/dev/null 2>&1; then
      PYFLAKES_PY="$cand"
      break
    fi
  fi
done

if [ -z "$PYFLAKES_PY" ]; then
  if [ "$ALLOW_NO_PYFLAKES" -eq 1 ]; then
    printf '[release_check] WARNING: pyflakes not installed on python3 or .venv/bin/python — skipping F821/F823 check (--allow-no-pyflakes)\n' >&2
    record "pyflakes F821/F823 ($BASE_REF..HEAD)" 0 "skipped — --allow-no-pyflakes"
  else
    printf '[release_check] ERROR: pyflakes not installed on python3 or .venv/bin/python (install pyflakes or pass --allow-no-pyflakes)\n' >&2
    record "pyflakes F821/F823 ($BASE_REF..HEAD)" 1 "pyflakes not installed (pass --allow-no-pyflakes to override)"
  fi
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

# --- 3. input-reference drift ---------------------------------------------
gen_out=$(PYTHONPATH="$LINT_PYTHONPATH" "$LINT_PY" tools/gen_input_reference.py --check 2>&1); gen_rc=$?
if [ "$gen_rc" -eq 0 ]; then
  record "input_reference drift" 0
else
  record "input_reference drift" 1 \
    "docs/input_reference.md differs or refused — rerun tools/gen_input_reference.py and commit"
  printf '%s\n' "$gen_out" | head -30
fi

# --- 4. origin-delta blob scan (> 1 MB) -----------------------------------
big=$(git rev-list --objects "$BASE_REF"..HEAD 2>/dev/null \
      | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
      | awk '$1=="blob" && $3>1048576 {printf "%.1fMB %s\n", $3/1048576, $4}')
if [ -z "$big" ]; then
  record "blob scan ($BASE_REF..HEAD, >1MB)" 0
else
  record "blob scan ($BASE_REF..HEAD, >1MB)" 1 "$(printf '%s' "$big" | wc -l | tr -d ' ') blob(s)"
  printf '%s\n' "$big"
fi

# --- 5. secrets grep over the added lines of the delta --------------------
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

# --- 6. personal HPC scratch/home paths check -----------------------------
hpc_out=$("$LINT_PY" - "$BASE_REF" <<'PY' 2>&1
import ast
import re
import subprocess
import sys
from pathlib import Path

base_ref = sys.argv[1]
PAT = re.compile(
    r"/pscratch/sd/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
    r"|/global/homes/"
    r"|/work2/[0-9]+/"
)
SCOPES = ("src/", "tools/", "config/", "services/*/src/")
SELF = "tools/release_check.sh"

tracked = subprocess.check_output(
    ["git", "ls-files", "--", *SCOPES], text=True
).splitlines()

hits = []
for rel in tracked:
    if not rel or rel == SELF:
        continue
    p = Path(rel)
    if not p.is_file():
        continue
    text = p.read_text(encoding="utf-8", errors="replace")
    if not PAT.search(text):
        continue
    if rel.startswith("src/") and rel.endswith(".py"):
        try:
            tree = ast.parse(text, rel)
        except SyntaxError:
            for lineno, line in enumerate(text.splitlines(), 1):
                if PAT.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")
            continue
        doc_ids = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (node.body and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)):
                    doc_ids.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and id(node) not in doc_ids and PAT.search(node.value)):
                hits.append(f"{rel}:{node.lineno}: {node.value.strip()[:120]}")
    else:
        for lineno, line in enumerate(text.splitlines(), 1):
            if PAT.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")

# Also refuse any personal HPC path introduced in comments/docstrings since base_ref.
diff_text = subprocess.check_output(
    ["git", "diff", "-U0", f"{base_ref}..HEAD", "--", *SCOPES], text=True
)
cur_file = ""
for line in diff_text.splitlines():
    if line.startswith("+++ b/"):
        cur_file = line[6:]
    elif line.startswith("+") and not line.startswith("+++") and cur_file != SELF:
        body = line[1:]
        if PAT.search(body):
            entry = f"{cur_file} (added): {body.strip()[:120]}"
            if entry not in hits:
                hits.append(entry)

if hits:
    for item in hits[:20]:
        print(item)
    print(f"{len(hits)} personal HPC path hit(s) found")
    raise SystemExit(1)
print("0 hits")
PY
); hpc_rc=$?
hpc_tail=$(printf '%s\n' "$hpc_out" | tail -1)
if [ "$hpc_rc" -eq 0 ]; then
  record "personal HPC paths scan" 0
else
  record "personal HPC paths scan" "$hpc_rc" "$hpc_tail"
  printf '%s\n' "$hpc_out" | head -20
fi

# --- 7. git status cleanliness --------------------------------------------
dirty=$(git status --porcelain)
if [ -z "$dirty" ]; then
  record "git status clean" 0
else
  record "git status clean" 1 "$(printf '%s\n' "$dirty" | wc -l | tr -d ' ') path(s) uncommitted"
  printf '%s\n' "$dirty" | head -10
fi

# --- optional: fastloop check-mode on an allocation -----------------------
if [ "$WITH_ALLOCATION" -eq 1 ]; then
  if [ -z "$FASTLOOP_SBATCH" ]; then
    record "fastloop check" 1 "RC_FASTLOOP_SBATCH not set (set path to run_fastloop.sbatch)"
  elif [ ! -f "$FASTLOOP_SBATCH" ]; then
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
