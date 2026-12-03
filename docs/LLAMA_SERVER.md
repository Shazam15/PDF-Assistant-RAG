# ATLAS con llama.cpp `llama-server` (speculative decoding n-gram)

Ollama no expone el speculative decoding para Qwen3-4B. `llama-server` usa el
mismo motor (llama.cpp), el mismo GGUF y la misma cuantización, y además:

- **Speculative decoding n-gram (prompt lookup).** Propone tokens copiados del
  propio contexto y el modelo los verifica en una sola pasada. La salida es la
  misma que sin él (verificación sin pérdida). En ATLAS encaja bien: las
  respuestas copian frases de los fragmentos recuperados y los JSON de auditoría
  repiten identificadores y extractos.
- Flash attention, KV cache cuantizado, número de slots y contexto por flags.

El backend solo cambia de cliente: `LLM_BACKEND=openai` usa `ChatOpenAI` contra
la API compatible con OpenAI del servidor (`backend/app/rag/llm_client.py`).
Embeddings y reranker no cambian.

## 1. Mismo GGUF que usa Ollama

Para que la comparación sea justa, usa el blob que ya descargó Ollama:

```bash
ollama show --modelfile qwen3:4b-instruct-2507-q4_K_M | grep '^FROM'
```

La ruta que muestra `FROM` (`.../models/blobs/sha256-...`) es el GGUF y se pasa
tal cual a `-m`. La alternativa es descargar `Qwen3-4B-Instruct-2507` en
`Q4_K_M` desde Hugging Face. En ese caso los pesos pueden diferir del blob de
Ollama.

## 2. Instalar llama.cpp

- **macOS:** `brew install llama.cpp`
- **Windows (T4):** el zip `llama-*-bin-win-cuda-*.zip` de
  <https://github.com/ggml-org/llama.cpp/releases>.
- **Linux:** compílalo con `-DGGML_CUDA=ON`.

Los flags de speculative decoding cambian entre versiones. Los de abajo son los
de la documentación actual de `master`
([docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)).
Compruébalos con `llama-server --help`, porque las versiones antiguas usaban
`--draft-max`/`--draft-min`.

## 3. Arrancar el servidor

**Mac M1 8 GB:**

```bash
llama-server -m <ruta-al-gguf> -c 8192 -ngl all -np 1 -fa on \
  --jinja --metrics --port 8080 \
  --spec-type ngram-simple --spec-draft-n-max 16
```

En el Mac deja el KV cache en f16, sin `-ctk`/`-ctv`, porque `q8_0` medido allí bajó el decode un 20 %.

Medido el 2026-12-03 con el `llama-server` que trae Ollama 0.40.18 (`/Applications/Ollama.app/Contents/Resources/llama-server`) y 5 preguntas en C4:
- `llama-server` da las mismas respuestas que Ollama, a la misma velocidad (16,1 tok/s).
- `ngram-simple` aceptó solo el 8,7 % de los tokens propuestos (178/2.054), así que el decode no cambió (16,0 tok/s). El modelo parafrasea en español fuentes que a menudo están en inglés, y casi no copia texto literal del prompt.

Evidencia: `backend/evaluation/paper/latency_tests/` en `perf/latency-bench` (`A-mac-llama-base`, `A-mac-llama-ngram`).

**Servidor Windows con la T4** (accesible desde el cliente ATLAS):

```powershell
llama-server.exe -m <ruta-al-gguf> -c 8192 -ngl all -np 1 -fa on -ctk q8_0 -ctv q8_0 `
  --jinja --metrics --host 0.0.0.0 --port 8080 `
  --spec-type ngram-simple --spec-draft-n-max 16
```

Abre el puerto 8080 en el firewall igual que el 11434 de Ollama
(`GUIA_CONFIG_B.md`). No dejes Ollama y `llama-server` con el mismo modelo
cargado a la vez en la misma GPU.

| Flag | Por qué |
|---|---|
| `-c 8192` | Igual que `LLM_CONTEXT_WINDOW`. Con este backend el contexto lo fija el servidor: el backend no envía `num_ctx`. |
| `-ngl all` | Todas las capas en GPU. Con offloading la latencia empeora. |
| `-np 1` | Un slot: un usuario a la vez y todo el contexto para él. |
| `-fa on -ctk q8_0 -ctv q8_0` | Flash attention y KV cache en 8 bits (solo en la T4; en el Mac, f16). Ver `docs/OLLAMA_RENDIMIENTO.md`. No uses `q4_0`. |
| `--spec-type ngram-simple` | Prompt lookup sin modelo borrador. Busca los últimos `--spec-ngram-simple-size-n` tokens (12 por defecto) en el historial y propone lo que seguía. |
| `--spec-draft-n-max 16` | Tokens propuestos como máximo por paso. |

**Ajustes que conviene medir, uno a la vez:**
- `--spec-ngram-simple-size-n 6`: coincidencias más cortas, así que propone más a menudo, pero acierta menos.
- `--spec-draft-n-max 32` o `64`.
- `--spec-type ngram-mod`: pool de n-gramas compartido entre peticiones.

**Modelo borrador (solo T4, si el n-gram no basta).** Necesita la misma familia y
el mismo tokenizador:

```bash
llama-server ... -md <Qwen3-0.6B-Q8_0.gguf> -ngld all --spec-type draft-simple --spec-draft-n-max 8
```

En el Mac 8 GB no lo uses: el segundo modelo y su KV cache compiten por la memoria.

## 4. Configurar ATLAS

En la `.env` del backend:

```
LLM_BACKEND=openai
LLM_BASE_URL=http://localhost:8080/v1        # o http://<IP-servidor>:8080/v1
LLM_OPENAI_MODEL=                            # vacío con llama-server (sirve un solo modelo)
```

- `/no_think` sigue en los prompts y además se envía
  `chat_template_kwargs.enable_thinking=false` cuando `LLM_DISABLE_THINKING=True`.
- La salida estructurada (`json_schema` y `json_object`) llega al servidor como
  `response_format`. `llama-server` la convierte en gramática.
- `llama-server` sirve un solo modelo. `CODE_REVIEW_LLM_MODEL` no aplica: el
  revisor de código usa ese mismo modelo.
- `keep_alive` y `LLM_KEEP_ALIVE` no aplican: el modelo queda residente
  mientras el servidor esté vivo.

## 5. Medir

1. Con el servidor arrancado, ejecuta el banco de latencia (rama `perf/latency-bench`):

   ```bash
   python evaluation/paper/06_latency_bench.py run --label A-mac-opt-llamacpp-ngram --user-email atlas-eval@eval.test
   python evaluation/paper/06_latency_bench.py report A-mac A-mac-opt-llamacpp-ngram
   ```

   Con este backend la instrumentación registra tokens y tiempo de pared por
   llamada, no la duración de prefill y decode por separado.
2. **Tasa de aceptación** del speculative decoding:

   ```bash
   curl -s localhost:8080/metrics | grep spec_decode
   ```

   `accepted_tokens_total / draft_tokens_total` es la tasa de aceptación. El log
   del servidor también muestra `draft acceptance rate = ...`.
3. **Calidad.** A temperatura 0 las respuestas deben coincidir casi siempre con
   las de `llama-server` sin `--spec-type`. Las diferencias frente a Ollama
   vienen de la plantilla de chat y del muestreo, no del speculative decoding.
   Compara faithfulness con `04_ragas_score.py` sobre el subconjunto.

Para la latencia, compara siempre `llama-server` con y sin `--spec-type` en la
misma máquina. Así aíslas el efecto del speculative decoding del cambio de
servidor.
