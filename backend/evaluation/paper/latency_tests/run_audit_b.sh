#!/usr/bin/env bash
# Prueba 11 de la configuración B: auditoría de C5 que conserva la evidencia cuando no marca
# ningún pasaje como relevante (RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY, rama
# perf-b/audit-keep-evidence = perf-b/combined + el interruptor). Solo C5, 20 preguntas.
#
# Base y variante corren el mismo código con los interruptores de la prueba 9; solo cambia
# el nuevo interruptor, así que la diferencia es la de la auditoría:
#   <TAG>-aud-base  perf-b/audit-keep-evidence, interruptores de la prueba 9
#   <TAG>-aud       lo mismo + RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY=true
# con TAG = B-t4-14b para el 14B y B-t4 para el 4B. Por defecto corre primero el 14B, que es
# donde se espera el efecto, y después el 4B (MODELS="..." elige cuáles y en qué orden).
#
# El servidor debe estar en su estado normal: caché KV en f16 (sin OLLAMA_KV_CACHE_TYPE).
#
#   tmux new -s aud
#   cd <repo> && ~/atlas-latency/run_audit_b.sh 2>&1 | tee -a ~/atlas-latency/run_audit_b.log
#
# Unas 3,5 horas con los dos modelos (14B ~2 h 20 min, 4B ~1 h 20 min). Reanudable: relánzalo
# con el mismo comando. Al final de cada modelo compara calidad (dos criterios), tipos de fallo
# (failure_analysis.py) y latencia, y escribe los informes junto al script.
# SMOKE=1 corre solo una pregunta (SMOKE_Q, por defecto q005, donde el 14B se abstenía por la
# auditoría) con etiquetas *-aud-smoke*.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export ATLAS_REPO="${ATLAS_REPO:-$(git rev-parse --show-toplevel)}"
export EVAL_USER=atlas-eval-b@eval.test EXPECT_OLLAMA=0.33.0
REF_MODEL=qwen3:4b-instruct-2507-q4_K_M
EMBED=qwen3-embedding:0.6b
MODELS="${MODELS:-qwen3:14b-q4_K_M $REF_MODEL}"
BRANCH="${AUD_BRANCH:-perf-b/audit-keep-evidence}"
SWITCHES=(EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_CHECK_PARENT_TEXT=true
          EVIDENCE_ROBUST_SENTENCE_SPLIT=true DIRECT_RAG_MAX_ATTEMPTS=1
          RESEARCH_SHARED_EVIDENCE_PREFIX=true)
export DATASET="${DATASET:-$HERE/subset20.jsonl}"
if [ "${SMOKE:-}" = 1 ]; then
  SMOKE_DS="$(mktemp "${TMPDIR:-/tmp}/atlas-smoke.XXXXXX")"
  grep "\"id\": *\"${SMOKE_Q:-q005}\"" "$DATASET" > "$SMOKE_DS"; export DATASET="$SMOKE_DS"
fi
cd "$ATLAS_REPO"
git rev-parse -q --verify "$BRANCH^{commit}" >/dev/null || { echo "No existe la rama $BRANCH."; exit 1; }
git show "$BRANCH:backend/app/config.py" | grep -q RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY \
  || { echo "La rama $BRANCH no tiene RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY."; exit 1; }

# Caché KV en f16, medida con el 4B como referencia (ver run_combined_b.sh).
F16_MIB=3694
OLLAMA=$(grep -E '^OLLAMA_BASE_URL=' backend/.env | tail -1 | cut -d= -f2- | tr -d '"'); OLLAMA="${OLLAMA%/}"
size_mib() { curl -s -m 10 "$OLLAMA/api/ps" | python3 -c "
import sys,json
m=[m for m in json.load(sys.stdin)['models'] if m['name']=='$1' and m.get('context_length')==8192]
print(round(m[0]['size']/2**20) if m else -1)"; }
loaded() { curl -s -m 10 "$OLLAMA/api/ps" | python3 -c "
import sys,json; print(' '.join(m['name'] for m in json.load(sys.stdin)['models']))"; }
mib=$(size_mib "$REF_MODEL")
if [ "$mib" -lt 0 ]; then
  curl -s -m 300 "$OLLAMA/api/generate" -d "{\"model\":\"$REF_MODEL\",\"prompt\":\"ok\",\"stream\":false,\"options\":{\"num_ctx\":8192,\"num_predict\":1}}" >/dev/null
  mib=$(size_mib "$REF_MODEL")
fi
if [ "$mib" -lt 0 ] || [ $((F16_MIB - mib)) -ge 400 ]; then
  echo "El 4B ocupa $mib MiB (en f16: $F16_MIB). Quita OLLAMA_KV_CACHE_TYPE en Windows y reinicia Ollama."; exit 1
fi
echo "  OK    caché KV en f16 (4B: $mib MiB)"

PY="$ATLAS_REPO/.venv/bin/python"; [ -x "$PY" ] || PY="$ATLAS_REPO/backend/.venv/bin/python"
quiet() { grep -v -E "WARNING|INFO|HF Hub|Loading weights"; }
BENCH_WT="${LATENCY_BENCH_WT:-/tmp/atlas-perf-b}"
EVAL_WT=""
trap '[ -n "$EVAL_WT" ] && git -C "$ATLAS_REPO" worktree remove --force "$EVAL_WT" 2>/dev/null' EXIT

for MODEL in $MODELS; do
  case "$MODEL" in
    "$REF_MODEL")       TAG=B-t4     REPORT=informe_B_aud     FALLOS=fallos_C5_aud_4b ;;
    qwen3:14b-q4_K_M)   TAG=B-t4-14b REPORT=informe_B_14b_aud FALLOS=fallos_C5_aud_14b ;;
    *) echo "Modelo sin etiqueta definida: $MODEL" >&2; exit 2 ;;
  esac
  BASE=$TAG-aud-base AUD=$TAG-aud
  [ "${SMOKE:-}" = 1 ] && BASE=$TAG-aud-smoke-base AUD=$TAG-aud-smoke
  cd "$ATLAS_REPO"
  echo; echo "################ $(date '+%F %T') Modelo $MODEL"
  # El preflight exige que no haya otros modelos cargados además del generador y los embeddings.
  for m in $(loaded); do
    [ "$m" = "$MODEL" ] || [ "$m" = "$EMBED" ] && continue
    curl -s -m 60 "$OLLAMA/api/generate" -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null; echo "  OK    $m descargado"
  done
  sleep 3
  LLM_MODEL=$MODEL "$HERE/preflight_b.sh" || { echo "Corrige lo anterior y relanza."; exit 1; }

  for spec in "$BASE" "$AUD"; do
    extra=(); [ "$spec" = "$AUD" ] && extra=(RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY=true)
    echo; echo "################ $(date '+%F %T') $spec"
    systemd-inhibit --what=idle:sleep --why="Latencia ATLAS $spec" "$HERE/run_branch_test.sh" \
      "$BRANCH" "$spec" C5 LLM_MODEL=$MODEL "${SWITCHES[@]}" "${extra[@]}" \
      && echo "OK     $spec" || { echo "FALLA  $spec (código $?; relanza para reintentar)"; exit 1; }
  done

  echo; echo "################ Comparación $MODEL $(date '+%F %T')"
  if [ -z "$EVAL_WT" ]; then   # criterio corregido: necesita el código del revisor de la rama
    EVAL_WT="$(mktemp -d "${TMPDIR:-/tmp}/atlas-aud-eval.XXXXXX")/wt"
    git worktree add -q --detach "$EVAL_WT" "$BRANCH"
    ln -s "$ATLAS_REPO/backend/.env" "$EVAL_WT/backend/.env"
    ln -s "$ATLAS_REPO/backend/data" "$EVAL_WT/backend/data"
    ln -sfn "$ATLAS_REPO/backend/evaluation/paper/results" "$EVAL_WT/backend/evaluation/paper/results"
  fi
  cd "$EVAL_WT/backend"
  echo; echo "=== C5, criterio del artículo (fragmento hijo)"
  "$PY" "$HERE/quality_compare.py" "$BASE" "$AUD" --dataset "$DATASET" --condition C5 2>&1 | quiet
  echo; echo "=== C5, criterio corregido (pasaje padre)"
  EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_ROBUST_SENTENCE_SPLIT=true \
    "$PY" "$HERE/quality_compare.py" "$BASE" "$AUD" --dataset "$DATASET" --condition C5 --parent 2>&1 \
    | quiet | grep -E "^\| (respaldo|completitud)"
  echo; echo "=== Tipos de fallo"
  out=(); [ "${SMOKE:-}" != 1 ] && out=(--output "$HERE/$FALLOS.md")
  "$PY" "$HERE/failure_analysis.py" "$BASE" "$AUD" --dataset "$DATASET" --condition C5 "${out[@]}" 2>&1 \
    | quiet | sed -n '/^## Resumen/,/^## Planificación cortada/p' | grep -v "^## Planificación cortada"

  if [ "${SMOKE:-}" != 1 ] && cd "$BENCH_WT/backend" 2>/dev/null && [ -f evaluation/paper/06_latency_bench.py ] \
     && [ -e evaluation/paper/results ]; then
    echo; echo "=== Informe C5"
    "$PY" evaluation/paper/06_latency_bench.py report "$BASE" "$AUD" --conditions C5 \
      --dataset "$DATASET" --output "$HERE/${REPORT}_C5.md" 2>&1 | quiet
  elif [ "${SMOKE:-}" != 1 ]; then
    echo "Sin informe de 06_latency_bench.py: falta el worktree $BENCH_WT con el enlace results (ver el README)."
  fi
done
echo; echo "################ FIN $(date '+%F %T')"
