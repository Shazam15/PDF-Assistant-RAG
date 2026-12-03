#!/usr/bin/env bash
# Validación con 20 preguntas (latency_subset.jsonl) de los arreglos del revisor
# en C4 con el 4B: base, arreglos y arreglos + 1 intento. Reanudable.
#   cd <repo> && ~/atlas-latency/run_val20_b.sh 2>&1 | tee -a ~/atlas-latency/run_val20_b.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export ATLAS_REPO="${ATLAS_REPO:-$(git rev-parse --show-toplevel)}"
export EVAL_USER=atlas-eval-b@eval.test EXPECT_OLLAMA=0.33.0 DATASET="${DATASET:-$HERE/subset20.jsonl}"
M=LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M
FIX="EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_CHECK_PARENT_TEXT=true EVIDENCE_ROBUST_SENTENCE_SPLIT=true"
cd "$ATLAS_REPO"
"$HERE/preflight_b.sh" || { echo "Corrige lo anterior y relanza."; exit 1; }
run() { local label=$1 branch=$2; shift 2
  echo; echo "################ $(date '+%F %T') $label"
  systemd-inhibit --what=idle:sleep --why="Latencia ATLAS $label" "$HERE/run_branch_test.sh" "origin/$branch" "$label" C4 "$@" \
    && echo "OK     $label" || echo "FALLA  $label (código $?; relanza para reintentar)"; }
run B-t4-lt20-base          frontend/tailwind-v3-no-avx2-fallback $M
run B-t4-lt20-fdc-fix       perf-b/first-draft-citations          $M $FIX
run B-t4-lt20-fdc-fix-1call perf-b/first-draft-citations          $M $FIX DIRECT_RAG_MAX_ATTEMPTS=1
echo; echo "################ FIN $(date '+%F %T')"
