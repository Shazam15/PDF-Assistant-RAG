#!/usr/bin/env bash
# Prueba 7 de la configuración B: KV cache en q8_0 (con flash attention) en la T4,
# C4 con el 4B sobre las 20 preguntas, rama base. Se compara con B-t4-lt20-base,
# que se midió el 2026-12-03 con el servidor sin estas variables.
#
# Antes, en el servidor Windows: OLLAMA_FLASH_ATTENTION=1 y OLLAMA_KV_CACHE_TYPE=q8_0,
# y reiniciar Ollama. Al terminar, quitar las dos variables y reiniciar Ollama.
#
#   tmux new -s kvq8
#   cd <repo> && ~/atlas-latency/run_kvq8_b.sh 2>&1 | tee -a ~/atlas-latency/run_kvq8_b.log
#
# Con el argumento "fa" mide solo flash attention (OLLAMA_KV_CACHE_TYPE sin definir),
# etiqueta B-t4-lt20-fa, para separar el efecto de cada variable; como el tamaño no la
# delata, exige FA_CONFIRMED=1 tras verla en el log. CHECK_ONLY=1 solo comprueba. Reanudable.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export ATLAS_REPO="${ATLAS_REPO:-$(git rev-parse --show-toplevel)}"
export EVAL_USER=atlas-eval-b@eval.test EXPECT_OLLAMA=0.33.0 DATASET="${DATASET:-$HERE/subset20.jsonl}"
MODEL=qwen3:4b-instruct-2507-q4_K_M
MODE="${1:-kvq8}"
case "$MODE" in
  kvq8) LABEL=B-t4-lt20-kvq8 ;;
  fa)   LABEL=B-t4-lt20-fa ;;
  *)    echo "Uso: $0 [kvq8|fa]" >&2; exit 2 ;;
esac
# Memoria del 4B cargado con num_ctx 8192 y KV en f16, medida con /api/ps el 2026-12-03
# justo después de B-t4-lt20-base. Con q8_0 el KV pasa de ~1152 a ~612 MiB, así que el
# modelo debe ocupar unos 540 MiB menos; flash attention sola cambia mucho menos.
F16_MIB=3694
cd "$ATLAS_REPO"
"$HERE/preflight_b.sh" || { echo "Corrige lo anterior y relanza."; exit 1; }

# Comprueba lo aplicado, no lo configurado: Ollama vuelve a f16 sin avisar si no puede.
OLLAMA=$(grep -E '^OLLAMA_BASE_URL=' backend/.env | tail -1 | cut -d= -f2- | tr -d '"'); OLLAMA="${OLLAMA%/}"
mib=$(curl -s -m 10 "$OLLAMA/api/ps" | python3 -c "
import sys,json
m=[m for m in json.load(sys.stdin)['models'] if m['name']=='$MODEL' and m.get('context_length')==8192]
print(round(m[0]['size']/2**20) if m else -1)")
drop=$((F16_MIB - mib))
echo "== KV cache: el 4B ocupa $mib MiB con num_ctx 8192 (en f16: $F16_MIB MiB; diferencia $drop MiB)"
if [ "$mib" -lt 0 ]; then
  echo "No se pudo leer el tamaño del modelo en /api/ps."; exit 1
elif [ "$MODE" = kvq8 ] && [ "$drop" -lt 400 ]; then
  echo "El KV sigue en f16: q8_0 no se aplicó. Revisa las variables en Windows, reinicia Ollama"
  echo "y busca 'K (q8_0)' en %LOCALAPPDATA%\\Ollama\\server.log."; exit 1
elif [ "$MODE" = fa ] && [ "$drop" -ge 400 ]; then
  echo "El KV parece cuantizado: para la prueba 'fa' quita OLLAMA_KV_CACHE_TYPE y reinicia Ollama."; exit 1
elif [ "$MODE" = fa ] && [ "${FA_CONFIRMED:-}" != 1 ]; then
  # Flash attention sola casi no cambia el tamaño, así que solo el log de Windows la confirma.
  echo "Flash attention no se distingue desde aquí. Busca 'Flash Attention enabled' (o flash_attn = 1)"
  echo "en %LOCALAPPDATA%\\Ollama\\server.log y relanza con FA_CONFIRMED=1."; exit 1
fi
echo "OK     tamaño coherente con la prueba $MODE"
[ "${CHECK_ONLY:-}" = 1 ] && { echo "CHECK_ONLY=1: no se corre nada."; exit 0; }

echo; echo "################ $(date '+%F %T') $LABEL"
systemd-inhibit --what=idle:sleep --why="Latencia ATLAS $LABEL" "$HERE/run_branch_test.sh" \
  origin/frontend/tailwind-v3-no-avx2-fallback "$LABEL" C4 LLM_MODEL=$MODEL \
  && echo "OK     $LABEL" || { echo "FALLA  $LABEL (código $?; relanza para reintentar)"; exit 1; }

echo; echo "################ Comparación con B-t4-lt20-base"
cd backend && "$ATLAS_REPO/.venv/bin/python" "$HERE/quality_compare.py" B-t4-lt20-base "$LABEL" \
  --dataset "$DATASET" 2>&1 | grep -v -E "WARNING|INFO|HF Hub|Loading weights"
echo; echo "################ FIN $(date '+%F %T')"
echo "Recuerda: en Windows quita OLLAMA_FLASH_ATTENTION y OLLAMA_KV_CACHE_TYPE y reinicia Ollama."
