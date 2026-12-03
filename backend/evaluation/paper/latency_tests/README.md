# Pruebas pequeñas de latencia

Pruebas rápidas de las ramas `perf/*`. Cada prueba corre la ablación de siempre (`03_run_ablation.py`) sobre 5 preguntas, una repetición, con etiquetas nuevas. Los resultados del paper (`A-mac`, `B-t4*`) no se tocan.

| Archivo | Qué es |
|---|---|
| `subset5.jsonl` | Las 5 preguntas: q005, q014, q017, q031 y q036, una por dominio. Sus 5 PDFs están en `evidencia_mac/corpus_5pdf.csv`. |
| `run_branch_test.sh` | Corre el subconjunto contra cualquier rama, en un *worktree* temporal. No cambia la rama del checkout principal. |
| `evidencia_mac/` | Resultados brutos de la configuración A (`runs.jsonl`, `run_meta.json`, `env.txt` con las variables usadas) e informes `informe_C4.md` / `informe_C5.md`. |

Son 5 preguntas y una sola repetición, así que las cifras sirven para descartar o priorizar, no para el paper. Lo que se decida se valida después con el subconjunto de 20 preguntas (`06_latency_bench.py`).

## Resultados en la configuración A (Mac M1 8 GB, 2026-12-02/03)

Ollama 0.40.18 (se actualizó solo) con `qwen3:4b-instruct-2507-q4_K_M`. Las cifras no son comparables con `A-mac` del paper.

### C4 (simple_rag)

| Etiqueta | Cambio | Mediana | Total | Llamadas LLM | Correctas | Veredicto |
|---|---|---|---|---|---|---|
| `A-mac-kvtest-f16` | base (KV f16) | 146 s | 632 s | 2,0 | 5/5 | referencia |
| `A-mac-kvtest-q8` | KV cache q8_0 | 167 s | 730 s | 2,0 | — | ❌ decode 15,5 → 12,5 tok/s |
| `A-mac-fdc-norm` | normalización de números | 133 s | 621 s | 2,0 | 5/5 | ➖ sola no evita la 2.ª llamada |
| `A-mac-fdc-1call` | normalización + 1 intento | 91 s | 423 s | 1,0 | 2/5 | ❌ la poda rompía respuestas |
| `A-mac-fdc-fix` | los 3 arreglos del revisor | 138 s | 645 s | 1,8 | 5/5 | ✅ sin falsos positivos numéricos |
| `A-mac-fdc-fix-1call` | 3 arreglos + 1 intento | **65 s** | **344 s** | 1,0 | 4/5 | ⚠️ q031 incorrecta; decidir con 20 preguntas |
| `A-mac-llama-base` | llama-server (mismo GGUF) | 139 s | 621 s | 2,0 | 5/5 | ✅ respuestas idénticas a Ollama |
| `A-mac-llama-ngram` | + speculative n-gram | 123 s | 585 s | 2,0 | 5/5 | ❌ aceptación 8,7 %, decode sin cambio |

### C5 (research_rag)

| Etiqueta | Cambio | Mediana | Total | Tiempo LLM | Correctas | Veredicto |
|---|---|---|---|---|---|---|
| `A-mac-c5-base` | base | 98 s | 599 s | 89 s | 3/5 | referencia |
| `A-mac-c5-prefix` | prefijo de evidencia compartido | **84 s** | **493 s** | 70 s | 3/5 | ✅ −18 %; el prefill de verify baja de 55 s a 14 s |
| `A-mac-c5-rerankbatch` | reranker por lotes (CPU) | 98 s | 598 s | 90 s | 3/5 | ➖ recuperación −3 %, pensado para B |

En C5 las tres variantes fallan las mismas dos preguntas, así que el fallo está en la recuperación, no en el cambio probado:
- q005 se abstiene;
- q017 no encuentra los datos.

### Qué explica cada resultado

- **KV q8_0:** reduce el KV cache a la mitad (1.152 → 612 MiB), pero en Metal descuantizar cuesta más de lo que ahorra con unos 5.500 tokens de contexto.
- **Primer borrador:** la segunda llamada se debía a dos fallos del revisor y a un comportamiento del modelo.
  - El revisor comparaba contra el fragmento hijo, aunque el modelo escribe desde el padre (`context_text`). Lo corrige `EVIDENCE_CHECK_PARENT_TEXT`.
  - El revisor partía frases en "*Ae.* albopictus" y dentro de citas entre comillas. Lo corrige `EVIDENCE_ROBUST_SENTENCE_SPLIT`.
  - El modelo deja de 3 a 7 frases sin cita por borrador. Esto no lo corrige ningún interruptor, y es lo que todavía fuerza la reescritura.
  - La reescritura también corrige errores de comprensión que el revisor no ve: en q031, el borrador dice "siglo XIX" en lugar de "época colonial". Por eso el modo de 1 intento pierde calidad.
- **Prefijo compartido:** verify y repair reutilizan el KV de la evidencia que ya leyó draft.
- **n-gram:** el modelo responde en español sobre fuentes que a menudo están en inglés y parafrasea. El n-gram solo acelera cuando la respuesta copia texto literal del prompt, así que casi no acierta.
- **Summarizer keep-alive:** recargar el modelo después de una ingesta cuesta unos 1 s. Medido aparte con la API de Ollama; no tiene etiqueta.

## Repetir en la configuración B (cliente Zorin + servidor Windows con la T4)

### Requisito: una base que corra en B

Las ramas `perf/*` salen de `feature/claim-mediation` (`d3a9940`). La configuración B usa `874b552` (`frontend/tailwind-v3-no-avx2-fallback`), y en esa base está lo que el cliente necesita:
- el perfil `lan_client`;
- los embeddings servidos por Ollama (`EMBEDDING_BACKEND=ollama`), con los que se indexó `atlas-eval-b`;
- la búsqueda léxica en Postgres.

Sin eso, las ramas `perf/*` calculan embeddings distintos de los del índice. **Hay que portar los cambios a esa base antes de medir en B.** Con este script basta con pasarle el nombre de la rama portada.

### Preparación en el Zorin

```bash
git fetch origin
cp -r backend/evaluation/paper/latency_tests ~/atlas-latency   # el script y el subconjunto, fuera del repo
export EVAL_USER=atlas-eval-b@eval.test                        # índice válido de B; nunca atlas-eval
```

`run_branch_test.sh` crea un *worktree* de la rama en `/tmp/atlas-latency-wt/`, enlaza `backend/data` y los `.env` del checkout principal, usa su `.venv` y copia los resultados a `backend/evaluation/paper/results/<etiqueta>/` junto con un `env.txt`. Si una corrida se corta, al relanzarla con la misma etiqueta continúa donde se quedó.

### Pruebas, en orden de prioridad para B

En B la recuperación es el 66 % del tiempo de research, así que primero va el reranker.

| # | Prueba | Comando (`~/atlas-latency/run_branch_test.sh …`) | Cambio en el servidor |
|---|---|---|---|
| 1 | Base C4 y C5 | `<base-B> B-t4-lt-base C4,C5` | ninguno |
| 2 | Reranker en la T4 por HTTP | `<retrieval-gpu-B> B-t4-lt-rerank-http C5 RERANKER_BACKEND=http RERANKER_URL=http://<IP-servidor>:8081/v1/rerank` | servir el reranker (ver abajo) |
| 3 | Reranker por lotes en CPU | `<retrieval-gpu-B> B-t4-lt-rerankbatch C5` | ninguno |
| 4 | Arreglos del revisor | `<first-draft-B> B-t4-lt-fdc-fix C4 EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_CHECK_PARENT_TEXT=true EVIDENCE_ROBUST_SENTENCE_SPLIT=true` | ninguno |
| 5 | Arreglos + 1 intento | igual que 4 + `DIRECT_RAG_MAX_ATTEMPTS=1`, etiqueta `B-t4-lt-fdc-fix-1call` | ninguno |
| 6 | Prefijo compartido | `<prefix-B> B-t4-lt-prefix C5 RESEARCH_SHARED_EVIDENCE_PREFIX=true` | ninguno |
| 7 | KV q8_0 en la T4 | `<base-B> B-t4-lt-kvq8 C4` | `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` y reiniciar Ollama |
| 8 | llama-server en la T4 (opcional) | `<llamacpp-B> B-t4-lt-llama C4 LLM_BACKEND=openai LLM_BASE_URL=http://<IP-servidor>:8080/v1` | `llama-server` con el mismo GGUF |

- **Prueba 2:** sirve el **mismo** cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) en la T4 con un servidor `/rerank` que lo admita, como TEI o Infinity. Así los rankings no cambian. Con otro modelo, por ejemplo un reranker GGUF en `llama-server --reranking`, ya no se compara solo la latencia.
  - `RERANKER_HTTP_SCORES=logit` si el servidor devuelve puntuaciones crudas.
  - `RERANKER_HTTP_SCORES=probability` si devuelve valores en [0, 1].
  - Verifica la escala con una consulta antes de medir.
- **Prueba 7:** se configura en el servidor Windows y se comprueba en `%LOCALAPPDATA%\Ollama\server.log` (`llama_kv_cache: ... K (q8_0)`). Lo explica `docs/OLLAMA_RENDIMIENTO.md` en `perf/ollama-fa-kvq8`. **Al terminar, quita las dos variables y reinicia Ollama**, porque afectan a todo lo que use ese servidor.
- **Prueba 8:** sigue `docs/LLAMA_SERVER.md` en `perf/llm-backend-llamacpp`. En el Mac el n-gram aceptó solo el 8,7 % de los tokens, así que probablemente tampoco rinda en la T4. Pruébalo solo si sobra tiempo. Para ver la aceptación: `curl -s <IP-servidor>:8080/metrics | grep spec_decode`.

### Informe

Desde un checkout en `perf/latency-bench`:

```bash
cd backend
../.venv/bin/python evaluation/paper/06_latency_bench.py report B-t4-lt-base B-t4-lt-fdc-fix B-t4-lt-fdc-fix-1call \
  --conditions C4 --dataset ~/atlas-latency/subset5.jsonl
```

Revisa también la calidad, respuesta por respuesta, contra la columna `reference` de `runs.jsonl`. Una mediana más baja no basta.
