#!/usr/bin/env bash
# Run the 5-question latency subset against any branch without touching the
# main checkout: the branch is checked out in a temporary git worktree that
# shares the main checkout's backend/data, .env files and virtualenv.
#
# Usage:
#   cd <repo> && EVAL_USER=atlas-eval-b@eval.test \
#     ~/atlas-latency/run_branch_test.sh <branch> <label> <conditions> [VAR=value ...]
#
# Example (config B, first-draft fixes, single attempt):
#   EVAL_USER=atlas-eval-b@eval.test ~/atlas-latency/run_branch_test.sh origin/perf-b/first-draft-citations \
#     B-t4-lt-fdc-fix-1call C4 EVIDENCE_NUMBER_NORMALIZATION=true \
#     EVIDENCE_CHECK_PARENT_TEXT=true EVIDENCE_ROBUST_SENTENCE_SPLIT=true DIRECT_RAG_MAX_ATTEMPTS=1
#
# Results are written straight into <repo>/backend/evaluation/paper/results/<label>/
# (the worktree only holds a symlink to it), so an interrupted run keeps what it
# logged and relaunching with the same label resumes. env.txt records the
# VAR=value overrides, which run_meta.json does not.
#
# EXPECT_OLLAMA=0.33.0 makes 03_run_ablation refuse to start, or stop mid-run,
# if the Ollama server reports another version (config B must stay on 0.33.0).
set -euo pipefail

if [ $# -lt 3 ] || [ -z "${EVAL_USER:-}" ]; then
  sed -n '2,23p' "$0"
  exit 2
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
# The repository is the one you run this from (or ATLAS_REPO), so the script
# also works from a copy kept outside the repo.
REPO="${ATLAS_REPO:-$(git rev-parse --show-toplevel 2>/dev/null || git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || true)}"
[ -n "$REPO" ] || { echo "Ejecútalo desde el checkout del repo o define ATLAS_REPO." >&2; exit 2; }
BRANCH="$1"; LABEL="$2"; CONDITIONS="$3"; shift 3
DATASET="${DATASET:-$HERE/subset5.jsonl}"
WT="${TMPDIR:-/tmp}/atlas-latency-wt/${BRANCH//\//_}"
RESULTS="$REPO/backend/evaluation/paper/results/$LABEL"

case "$LABEL" in
  A-mac|B-t4|B-t4-4b|B-t4-14b) echo "La etiqueta $LABEL pertenece al paper; usa otra." >&2; exit 2 ;;
esac

VENV=""
for candidate in "${ATLAS_VENV:-}" "$REPO/.venv" "$REPO/backend/.venv"; do
  if [ -n "$candidate" ] && [ -x "$candidate/bin/python" ]; then VENV="$candidate"; break; fi
done
[ -n "$VENV" ] || { echo "No encuentro el virtualenv; define ATLAS_VENV." >&2; exit 2; }

# Copy the dataset first: the worktree checkout may not contain it.
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/atlas-subset.XXXXXX")"
TMP_DATASET="$TMP_DIR/subset.jsonl"
cp "$DATASET" "$TMP_DATASET"

cleanup() {
  git -C "$REPO" worktree remove --force "$WT" 2>/dev/null || true
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
trap 'exit 129' HUP
git -C "$REPO" worktree remove --force "$WT" 2>/dev/null || true
mkdir -p "$(dirname "$WT")"
git -C "$REPO" worktree add --detach "$WT" "$BRANCH" >/dev/null

for path in backend/data backend/.env .env; do
  if [ -e "$REPO/$path" ] && [ ! -e "$WT/$path" ]; then ln -s "$REPO/$path" "$WT/$path"; fi
done

echo "== $LABEL | rama $BRANCH ($(git -C "$WT" rev-parse --short HEAD)) | $CONDITIONS | ${*:-sin variables extra}"
mkdir -p "$RESULTS"
printf '%s\n' "branch=$BRANCH" "commit=$(git -C "$WT" rev-parse HEAD)" \
  ${EXPECT_OLLAMA:+"expect_ollama=$EXPECT_OLLAMA"} "$@" > "$RESULTS/env.txt"

# The worktree's results/<label> is a symlink to the main checkout's folder:
# every run 03_run_ablation appends lands there at once, so nothing is lost if
# the run is interrupted, and relaunching resumes (03 skips logged runs).
# Removing the worktree deletes only the link, as with backend/data above.
mkdir -p "$WT/backend/evaluation/paper/results"
rm -rf "$WT/backend/evaluation/paper/results/$LABEL"
ln -s "$RESULTS" "$WT/backend/evaluation/paper/results/$LABEL"

EXTRA=()
[ -n "${EXPECT_OLLAMA:-}" ] && EXTRA+=(--expect-ollama "$EXPECT_OLLAMA")

cd "$WT/backend"
status=0
env "$@" "$VENV/bin/python" -u evaluation/paper/03_run_ablation.py \
  --label "$LABEL" --user-email "$EVAL_USER" \
  --dataset "$TMP_DATASET" --conditions "$CONDITIONS" --repeats 1 "${EXTRA[@]}" || status=$?

if [ "$status" -ne 0 ]; then
  echo "La corrida terminó con código $status; lo registrado está en $RESULTS. Relanza el mismo comando para continuar." >&2
  exit "$status"
fi
echo "Resultados en $RESULTS"
