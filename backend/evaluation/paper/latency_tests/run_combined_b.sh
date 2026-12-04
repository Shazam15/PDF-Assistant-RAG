#!/usr/bin/env bash
# Prueba 9 de la configuración B: los cambios que funcionaron por separado, juntos,
# en la rama perf-b/combined (retrieval-gpu + first-draft-citations + prompt-prefix-cache
# sobre 874b552). C4 y C5 con el 4B sobre las 20 preguntas, contra una base del mismo día.
#
#   B-t4-cmb-base  rama base, C4 y C5
#   B-t4-cmb       perf-b/combined con los tres arreglos del revisor, 1 intento en C4,
#                  prefijo de evidencia compartido en C5 y reranker por lotes (activo por
#                  defecto en esa rama, RERANK_BATCH_SIZE=32)
#
# El servidor debe estar en su estado normal: caché KV en f16 (sin OLLAMA_KV_CACHE_TYPE).
# Flash attention da igual: Ollama 0.33.0 ya la activa sola.
#
#   tmux new -s cmb
#   cd <repo> && ~/atlas-latency/run_combined_b.sh 2>&1 | tee -a ~/atlas-latency/run_combined_b.log
#
# Unos 90 minutos. Reanudable: relánzalo con el mismo comando. Al final compara latencia,
# tokens/s y calidad con los dos criterios de respaldo, y escribe los informes junto al script.
# SMOKE=1 corre solo q031 con etiquetas B-t4-cmb-smoke* para comprobar que todo arranca.
#
# MODEL=qwen3:14b-q4_K_M repite la prueba con el 14B (prueba 10): etiquetas B-t4-14b-cmb-base
# y B-t4-14b-cmb, informes informe_B_14b_cmb_C*.md. La caché KV se comprueba igual, con el 4B
# como referencia (es un ajuste global del servidor), y luego se descarga el 4B. Unas 3 horas.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export ATLAS_REPO="${ATLAS_REPO:-$(git rev-parse --show-toplevel)}"
export EVAL_USER=atlas-eval-b@eval.test EXPECT_OLLAMA=0.33.0
REF_MODEL=qwen3:4b-instruct-2507-q4_K_M
MODEL="${MODEL:-$REF_MODEL}"
case "$MODEL" in
  "$REF_MODEL")       TAG=B-t4     REPORT=informe_B_cmb ;;
  qwen3:14b-q4_K_M)   TAG=B-t4-14b REPORT=informe_B_14b_cmb ;;
  *) echo "Modelo sin etiqueta definida: $MODEL" >&2; exit 2 ;;
esac
BASE_BRANCH=origin/frontend/tailwind-v3-no-avx2-fallback
CMB_BRANCH="${CMB_BRANCH:-perf-b/combined}"
SWITCHES=(EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_CHECK_PARENT_TEXT=true
          EVIDENCE_ROBUST_SENTENCE_SPLIT=true DIRECT_RAG_MAX_ATTEMPTS=1
          RESEARCH_SHARED_EVIDENCE_PREFIX=true)
BASE=$TAG-cmb-base CMB=$TAG-cmb
export DATASET="${DATASET:-$HERE/subset20.jsonl}"
if [ "${SMOKE:-}" = 1 ]; then
  BASE=$TAG-cmb-smoke-base CMB=$TAG-cmb-smoke
  SMOKE_DS="$(mktemp "${TMPDIR:-/tmp}/atlas-smoke.XXXXXX")"
  grep '"id": *"q031"' "$DATASET" > "$SMOKE_DS"; export DATASET="$SMOKE_DS"
fi
cd "$ATLAS_REPO"
git rev-parse -q --verify "$CMB_BRANCH^{commit}" >/dev/null || { echo "No existe la rama $CMB_BRANCH (git fetch, o define CMB_BRANCH)."; exit 1; }
# Caché KV en f16: con q8_0 el 4B ocupa ~540 MiB menos (ver run_kvq8_b.sh). Se mide siempre
# con el 4B, que es la referencia; el tipo de caché es del servidor, no del modelo.
F16_MIB=3694
OLLAMA=$(grep -E '^OLLAMA_BASE_URL=' backend/.env | tail -1 | cut -d= -f2- | tr -d '"'); OLLAMA="${OLLAMA%/}"
size_mib() { curl -s -m 10 "$OLLAMA/api/ps" | python3 -c "
import sys,json
m=[m for m in json.load(sys.stdin)['models'] if m['name']=='$1' and m.get('context_length')==8192]
print(round(m[0]['size']/2**20) if m else -1)"; }
mib=$(size_mib "$REF_MODEL")
if [ "$mib" -lt 0 ]; then
  curl -s -m 300 "$OLLAMA/api/generate" -d "{\"model\":\"$REF_MODEL\",\"prompt\":\"ok\",\"stream\":false,\"options\":{\"num_ctx\":8192,\"num_predict\":1}}" >/dev/null
  mib=$(size_mib "$REF_MODEL")
fi
if [ "$mib" -lt 0 ] || [ $((F16_MIB - mib)) -ge 400 ]; then
  echo "El 4B ocupa $mib MiB (en f16: $F16_MIB). Quita OLLAMA_KV_CACHE_TYPE en Windows y reinicia Ollama."; exit 1
fi
echo "  OK    caché KV en f16 (4B: $mib MiB)"
if [ "$MODEL" != "$REF_MODEL" ]; then   # el preflight exige que no haya otros modelos cargados
  curl -s -m 60 "$OLLAMA/api/generate" -d "{\"model\":\"$REF_MODEL\",\"keep_alive\":0}" >/dev/null
  sleep 3; echo "  OK    4B descargado para dejar la T4 al $MODEL"
fi
LLM_MODEL=$MODEL "$HERE/preflight_b.sh" || { echo "Corrige lo anterior y relanza."; exit 1; }
echo "  INFO  $MODEL ocupa $(size_mib "$MODEL") MiB con num_ctx 8192"

run() {   # run <label> <branch> [VAR=value ...]
  local label=$1 branch=$2; shift 2
  echo; echo "################ $(date '+%F %T') $label"
  systemd-inhibit --what=idle:sleep --why="Latencia ATLAS $label" "$HERE/run_branch_test.sh" \
    "$branch" "$label" C4,C5 LLM_MODEL=$MODEL "$@" \
    && echo "OK     $label" || { echo "FALLA  $label (código $?; relanza para reintentar)"; exit 1; }
}
run "$BASE" "$BASE_BRANCH"
run "$CMB"  "$CMB_BRANCH" "${SWITCHES[@]}"

# La comparación con el criterio corregido necesita el código del revisor de perf-b/combined.
echo; echo "################ Comparación $(date '+%F %T')"
PY="$ATLAS_REPO/.venv/bin/python"; [ -x "$PY" ] || PY="$ATLAS_REPO/backend/.venv/bin/python"
WT="$(mktemp -d "${TMPDIR:-/tmp}/atlas-cmb-eval.XXXXXX")/wt"
git worktree add -q --detach "$WT" "$CMB_BRANCH"
trap 'git -C "$ATLAS_REPO" worktree remove --force "$WT" 2>/dev/null' EXIT
ln -s "$ATLAS_REPO/backend/.env" "$WT/backend/.env"
ln -s "$ATLAS_REPO/backend/data" "$WT/backend/data"
mkdir -p "$WT/backend/evaluation/paper"
ln -sfn "$ATLAS_REPO/backend/evaluation/paper/results" "$WT/backend/evaluation/paper/results"
cd "$WT/backend"
quiet() { grep -v -E "WARNING|INFO|HF Hub|Loading weights"; }
for cond in C4 C5; do
  echo; echo "=== $cond, criterio del artículo (fragmento hijo)"
  "$PY" "$HERE/quality_compare.py" "$BASE" "$CMB" --dataset "$DATASET" --condition $cond 2>&1 | quiet
  echo; echo "=== $cond, criterio corregido (pasaje padre)"
  EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_ROBUST_SENTENCE_SPLIT=true \
    "$PY" "$HERE/quality_compare.py" "$BASE" "$CMB" --dataset "$DATASET" --condition $cond --parent 2>&1 \
    | quiet | grep -E "^\| (respaldo|completitud)"
done

# 06_latency_bench.py solo está en perf-b/latency-bench: se usa su worktree, como run_all_b.sh.
BENCH_WT="${LATENCY_BENCH_WT:-/tmp/atlas-perf-b}"
if [ "${SMOKE:-}" != 1 ] && cd "$BENCH_WT/backend" 2>/dev/null && [ -f evaluation/paper/06_latency_bench.py ] \
   && [ -e evaluation/paper/results ]; then
  for cond in C4 C5; do
    echo; echo "=== Informe $cond"
    "$PY" evaluation/paper/06_latency_bench.py report "$BASE" "$CMB" --conditions $cond \
      --dataset "$DATASET" --output "$HERE/${REPORT}_$cond.md" 2>&1 | quiet
  done
elif [ "${SMOKE:-}" != 1 ]; then
  echo "Sin informe de 06_latency_bench.py: falta el worktree $BENCH_WT con el enlace results (ver el README)."
fi
echo; echo "################ FIN $(date '+%F %T')"
