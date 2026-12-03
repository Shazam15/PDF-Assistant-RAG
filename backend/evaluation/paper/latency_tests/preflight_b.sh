#!/usr/bin/env bash
# Comprobación previa a las pruebas de latencia de la configuración B (4B).
# No cambia nada: solo consulta Ollama, Postgres y el entorno local.
#   cd <repo> && ~/atlas-latency/preflight_b.sh      # termina con código 0 si todo está listo
# Variables opcionales: ATLAS_REPO, OLLAMA_URL (por defecto OLLAMA_BASE_URL de backend/.env),
# LLM_MODEL, EXPECT_OLLAMA y EVAL_USER.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${ATLAS_REPO:-$(git rev-parse --show-toplevel 2>/dev/null || git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || true)}"
[ -n "$REPO" ] || { echo "Ejecútalo desde el checkout del repo o define ATLAS_REPO." >&2; exit 2; }
ENV_FILE="$REPO/backend/.env"
MODEL="${LLM_MODEL:-qwen3:4b-instruct-2507-q4_K_M}"
EMBED="qwen3-embedding:0.6b"
WANT_OLLAMA="${EXPECT_OLLAMA:-0.33.0}"
EVAL_USER="${EVAL_USER:-atlas-eval-b@eval.test}"
env_value() { grep -E "^$1=" "$ENV_FILE" | tail -1 | cut -d= -f2- | tr -d '"'; }
PG_USER="$(env_value POSTGRES_USER)"; PG_USER="${PG_USER:-atlasUser}"
PG_DB="$(env_value POSTGRES_DB)"; PG_DB="${PG_DB:-atlas}"
OLLAMA="${OLLAMA_URL:-$(env_value OLLAMA_BASE_URL)}"
OLLAMA="${OLLAMA%/}"
fails=0
ok()   { echo "  OK    $*"; }
bad()  { echo "  FALLA $*"; fails=$((fails + 1)); }
warn() { echo "  AVISO $*"; }

echo "== Servidor Ollama ($OLLAMA)"
version=$(curl -s -m 5 "$OLLAMA/api/version" | python3 -c "import sys,json; print(json.load(sys.stdin)['version'])" 2>/dev/null)
if [ -z "$version" ]; then
  bad "no responde. Enciende la PC Windows, comprueba la IP con ipconfig y que Ollama escuche en 0.0.0.0:11434."
  echo; echo "Sin servidor no se puede seguir comprobando."; exit 1
fi
[ "$version" = "$WANT_OLLAMA" ] && ok "versión $version" || bad "versión $version (se espera $WANT_OLLAMA)"

tags=$(curl -s -m 10 "$OLLAMA/api/tags")
for m in "$MODEL" "$EMBED"; do
  echo "$tags" | python3 -c "import sys,json; sys.exit(0 if any(x['name']=='$m' for x in json.load(sys.stdin)['models']) else 1)" \
    && ok "modelo $m descargado" || bad "falta $m (ollama pull $m en Windows)"
done

# Otros modelos residentes quitan VRAM al 4B (OLLAMA_KEEP_ALIVE=-1 no los descarga).
others=$(curl -s -m 10 "$OLLAMA/api/ps" | python3 -c "
import sys,json
print(' '.join(m['name'] for m in json.load(sys.stdin)['models'] if m['name'] not in ('$MODEL','$EMBED')))")
[ -z "$others" ] && ok "no hay otros modelos cargados" || bad "cargados además: $others  ->  en Windows: ollama stop <modelo>"

dim=$(curl -s -m 60 "$OLLAMA/api/embed" -d "{\"model\":\"$EMBED\",\"input\":\"prueba\"}" \
      | python3 -c "import sys,json; print(len(json.load(sys.stdin)['embeddings'][0]))" 2>/dev/null)
[ "$dim" = "1024" ] && ok "embeddings de 1024 dimensiones (coinciden con el índice)" || bad "embeddings: dimensión '${dim:-error}' (se espera 1024)"

# Carga el generador con el mismo num_ctx que ATLAS y mira cuánto quedó en GPU.
curl -s -m 300 "$OLLAMA/api/generate" \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"ok\",\"stream\":false,\"options\":{\"num_ctx\":8192,\"num_predict\":1}}" >/dev/null
gpu=$(curl -s -m 10 "$OLLAMA/api/ps" | python3 -c "
import sys,json
m=[m for m in json.load(sys.stdin)['models'] if m['name']=='$MODEL']
print(round(100*m[0]['size_vram']/m[0]['size']) if m else -1)")
if [ "$gpu" = "100" ]; then ok "$MODEL cargado al 100 % en GPU"
elif [ "$gpu" = "-1" ]; then bad "$MODEL no quedó cargado"
else warn "$MODEL cargado al $gpu % en GPU (B-t4-4b tuvo 94 %); revisa ollama ps en Windows"; fi

rtt=$(python3 - "$OLLAMA" <<'EOF'
import sys, time, urllib.request
v = []
for _ in range(10):
    t = time.perf_counter(); urllib.request.urlopen(sys.argv[1] + "/api/version", timeout=5).read(); v.append((time.perf_counter() - t) * 1000)
print(f"{sorted(v)[len(v)//2]:.1f}")
EOF
)
ok "RTT mediano ${rtt} ms (en B-t4-4b: 5,5 ms)"

echo "== Cliente Zorin"
docker ps --format '{{.Names}} {{.Status}}' | grep -q 'pdf_rag_postgres.*healthy' && ok "PostgreSQL activo" || bad "PostgreSQL no está activo (docker compose up -d postgres)"
docs=$(docker exec pdf_rag_postgres psql -U "$PG_USER" -d "$PG_DB" -Atc \
  "select count(*) from documents d join users u on u.id=d.user_id where u.email='$EVAL_USER' and d.status='ready' and not coalesce(d.is_deleted,false)" 2>/dev/null)
[ "$docs" = "20" ] && ok "índice de $EVAL_USER: 20 documentos listos" || bad "índice de $EVAL_USER: '${docs:-error}' documentos listos (se esperan 20)"
[ -x "$REPO/.venv/bin/python" ] && ok "virtualenv $REPO/.venv" || bad "no existe $REPO/.venv"
[ -f "$HERE/subset5.jsonl" ] && ok "subconjunto de 5 preguntas" || bad "falta $HERE/subset5.jsonl"
git -C "$REPO" fetch -q origin 2>/dev/null
for b in frontend/tailwind-v3-no-avx2-fallback perf-b/retrieval-gpu perf-b/first-draft-citations perf-b/prompt-prefix-cache; do
  git -C "$REPO" rev-parse -q --verify "origin/$b" >/dev/null && ok "rama origin/$b" || bad "no existe origin/$b"
done
command -v tmux >/dev/null && ok "tmux" || warn "tmux no está instalado"
[ -n "${TMUX:-}" ] && ok "dentro de tmux" || warn "no estás dentro de tmux: si se cierra la terminal, la corrida se corta (lo registrado se conserva)"

echo
if [ "$fails" -eq 0 ]; then echo "Todo listo."; else echo "$fails comprobación(es) fallaron."; fi
exit "$fails"
