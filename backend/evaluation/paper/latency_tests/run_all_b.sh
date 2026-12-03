#!/usr/bin/env bash
# Corre, en orden, las pruebas de latencia de la configuración B con el modelo 4B
# que no requieren cambiar nada en el servidor (pruebas 1, 3, 4, 5 y 6 del
# README de latency_tests). Antes ejecuta preflight_b.sh y se detiene si falla.
# Es reanudable: relánzalo con el mismo comando y salta lo ya registrado.
#
#   tmux new -s lat
#   cd <repo> && ~/atlas-latency/run_all_b.sh 2>&1 | tee -a ~/atlas-latency/run_all_b.log
#
# El informe final usa 06_latency_bench.py del worktree de perf-b/latency-bench
# (LATENCY_BENCH_WT, por defecto /tmp/atlas-perf-b); si no existe, se omite.
#
# Las pruebas 2 (reranker por HTTP) y 7 (KV q8_0) cambian el servidor y se
# lanzan a mano (ver el README).
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${ATLAS_REPO:-$(git rev-parse --show-toplevel 2>/dev/null || git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || true)}"
[ -n "$REPO" ] || { echo "Ejecútalo desde el checkout del repo o define ATLAS_REPO." >&2; exit 2; }
export ATLAS_REPO="$REPO"
BENCH_WT="${LATENCY_BENCH_WT:-/tmp/atlas-perf-b}"
export EVAL_USER=atlas-eval-b@eval.test
export EXPECT_OLLAMA=0.33.0
M=LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M
R="$HERE/run_branch_test.sh"
FIX="EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_CHECK_PARENT_TEXT=true EVIDENCE_ROBUST_SENTENCE_SPLIT=true"
cd "$ATLAS_REPO"

"$HERE/preflight_b.sh" || { echo "Corrige lo anterior y relanza."; exit 1; }

declare -a summary=()
run() {   # run <label> <branch> <conditions> [VAR=value ...]
  local label=$1 branch=$2 conds=$3; shift 3
  echo; echo "################ $(date '+%F %T') $label"
  if systemd-inhibit --what=idle:sleep --why="Latencia ATLAS $label" "$R" "origin/$branch" "$label" "$conds" "$@"; then
    summary+=("OK     $label")
  else
    summary+=("FALLA  $label (código $?; relanza para reintentar)")
  fi
}

run B-t4-lt-base          frontend/tailwind-v3-no-avx2-fallback C4,C5 $M
run B-t4-lt-rerankbatch   perf-b/retrieval-gpu                  C5    $M
run B-t4-lt-fdc-fix       perf-b/first-draft-citations          C4    $M $FIX
run B-t4-lt-fdc-fix-1call perf-b/first-draft-citations          C4    $M $FIX DIRECT_RAG_MAX_ATTEMPTS=1
run B-t4-lt-prefix        perf-b/prompt-prefix-cache            C5    $M RESEARCH_SHARED_EVIDENCE_PREFIX=true

echo; echo "################ Resumen $(date '+%F %T')"
printf '%s\n' "${summary[@]}"

# Errores por ejecución: 03_run_ablation los registra y sigue; el informe los excluye.
# El resumen y el informe solo usan la biblioteca estándar.
PY="$ATLAS_REPO/.venv/bin/python"; [ -x "$PY" ] || PY=python3
"$PY" - "$ATLAS_REPO" <<'EOF'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]) / "backend/evaluation/paper/results"
for d in sorted(root.glob("B-t4-lt-*")):
    p = d / "runs.jsonl"
    if p.exists():
        rows = [json.loads(l) for l in p.open() if l.strip()]
        errs = [r["key"] for r in rows if r.get("error")]
        print(f"{d.name}: {len(rows)} ejecuciones, {len(errs)} con error" + (f" {errs}" if errs else ""))
EOF

# El informe lee los resultados por el enlace results del worktree (ver la preparación del README).
if cd "$BENCH_WT/backend" 2>/dev/null && [ -f evaluation/paper/06_latency_bench.py ] && [ -e evaluation/paper/results ]; then
  echo; echo "################ Informe"
  "$PY" evaluation/paper/06_latency_bench.py report \
    B-t4-lt-base B-t4-lt-fdc-fix B-t4-lt-fdc-fix-1call --conditions C4 \
    --dataset "$HERE/subset5.jsonl" --output "$HERE/informe_B_C4.md"
  "$PY" evaluation/paper/06_latency_bench.py report \
    B-t4-lt-base B-t4-lt-rerankbatch B-t4-lt-prefix --conditions C5 \
    --dataset "$HERE/subset5.jsonl" --output "$HERE/informe_B_C5.md"
else
  echo; echo "Sin informe: falta el worktree $BENCH_WT con el enlace results (ver la preparación del README)."
fi
