# Pruebas pequeñas de latencia

Pruebas rápidas de las ramas `perf/*` (configuración A, Mac) y `perf-b/*` (configuración B, Zorin + T4). Cada prueba corre la ablación de siempre (`03_run_ablation.py`) sobre 5 preguntas (cribado) o 20 (validación), una repetición, con etiquetas nuevas. Los resultados del paper (`A-mac`, `B-t4*`) no se tocan.

Resultados: [configuración A](#resultados-en-la-configuración-a-mac-m1-8-gb-2026-12-0203), [configuración B](#resultados-en-la-configuración-b-zorin--tesla-t4-2026-12-0304) y, con todo el detalle, el [diseño del experimento](RESULTADOS.md#diseño-del-experimento), las conclusiones y la tabla de qué funcionó, [`RESULTADOS.md`](RESULTADOS.md). Para una visión de conjunto, con las cifras clave, las conclusiones y los cambios al agente que se derivan, empieza por [`RESUMEN.md`](RESUMEN.md).

| Archivo | Qué es |
|---|---|
| `subset5.jsonl` | Las 5 preguntas: q005, q014, q017, q031 y q036, una por dominio. Sus 5 PDFs están en `evidencia_mac/corpus_5pdf.csv`. |
| `run_branch_test.sh` | Corre el subconjunto contra cualquier rama, en un *worktree* temporal. No cambia la rama del checkout principal. |
| `preflight_b.sh` | Comprobación previa de la configuración B: Ollama, modelos, VRAM, dimensión de embeddings, índice y ramas. No cambia nada. |
| `run_all_b.sh` | Corre `preflight_b.sh` y luego, en orden, las pruebas de B con el 4B que no cambian el servidor; al final, el informe. |
| `evidencia_mac/` | Resultados brutos de la configuración A (`runs.jsonl`, `run_meta.json`, `env.txt` con las variables usadas) e informes `informe_C4.md` / `informe_C5.md`. |
| **`RESUMEN.md`** | **Síntesis de todas las pruebas: cifras clave, conclusiones y cambios al agente que se derivan.** |
| **`RESULTADOS.md`** | **Todos los resultados (A y B), diseño del experimento, conclusiones y tabla de qué funcionó.** Se actualiza con cada prueba. |
| `subset20.jsonl` | Las 20 preguntas de validación (igual que `../latency_subset.jsonl`). |
| `run_val20_b.sh` | Validación con 20 preguntas en C4: base, arreglos del revisor y arreglos + 1 intento. |
| `run_kvq8_b.sh` | Prueba 7 (caché KV q8_0, o solo flash attention con `fa`); comprueba por la memoria del modelo que el servidor aplicó el cambio. |
| `run_combined_b.sh` | Prueba 9: base y `perf-b/combined` en C4 y C5 con 20 preguntas, y la comparación con los dos criterios de respaldo. `SMOKE=1` corre solo q031 para comprobar que arranca. Con `MODEL=qwen3:14b-q4_K_M` hace la prueba 10 con el 14B. |
| `run_audit_b.sh` | Pruebas 11 y 11b: C5 con 20 preguntas en `perf-b/audit-keep-evidence`, una base y una o varias variantes de la auditoría (`VARIANTS`: `all` conserva toda la evidencia, `top` solo los `AUD_TOP` pasajes más centrales); compara calidad, tipos de fallo y latencia. `SMOKE=1` corre una sola pregunta (`SMOKE_Q`). |
| `quality_compare.py` | Calidad, latencia y tokens/s por etiqueta y por pregunta, sin reescribir `results/tables/`; `--parent` usa el criterio corregido. |
| `measure_embeddings.py` | Cuánto pesan los embeddings, sueltos y dentro de C4/C5. |
| `failure_analysis.py` | Por qué un modelo responde mejor que otro: compara las trazas pregunta por pregunta y clasifica los fallos; `--replay-plan` repite la planificación de C5 con cada modelo. |
| `evidencia_b/` | Resultados brutos de la configuración B (`B-t4-lt*`, `B-t4-*cmb*`), informes de `06_latency_bench.py` y de `failure_analysis.py` (`fallos_C5_*`). |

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

## Resultados en la configuración B (Zorin + Tesla T4, 2026-12-03/04)

Ollama 0.33.0 en el servidor Windows con `qwen3:4b-instruct-2507-q4_K_M` al 100 % en GPU (`num_ctx` 8192); ATLAS, PostgreSQL y el reranker en el cliente Zorin (i7-2600, sin GPU); índice `atlas-eval-b`. Cada variante se compara con una base del mismo día: las cifras no son comparables con `B-t4-4b` del paper. Datos brutos en `evidencia_b/`; detalle en [`RESULTADOS.md`](RESULTADOS.md).

Calidad: completitud = fragmentos clave citados; respaldo con el criterio corregido (contra el pasaje padre que vio el modelo, `quality_compare.py --parent`). Con el criterio del paper (fragmento hijo), las variantes que reescriben menos parecen perder respaldo sin perderlo.

### C4 (simple_rag), validación con 20 preguntas

| Etiqueta | Cambio | Mediana | p95 | Decode | Completitud | Respaldo | Veredicto |
|---|---|---|---|---|---|---|---|
| `B-t4-lt20-base` | base | 51,3 s | 75,4 s | 52,9 tok/s | 0,875 | 0,900 | referencia |
| `B-t4-lt20-fdc-fix` | los 3 arreglos del revisor | 55,6 s | 73,2 s | 53,0 tok/s | 0,875 | 0,900 | ➖ sin efecto en latencia; necesario para el modo de 1 intento |
| `B-t4-lt20-fdc-fix-1call` | 3 arreglos + 1 intento | **36,2 s** | **48,9 s** | 53,3 tok/s | 0,875 | 0,895 | ✅ −29 % mediana, −35 % p95, misma calidad |
| `B-t4-lt20-fa` | flash attention forzada (KV f16) | 51,6 s | 74,6 s | 52,9 tok/s | 0,875 | 0,900 | ➖ respuestas idénticas: ya estaba activa |
| `B-t4-lt20-kvq8` | flash attention + KV cache q8_0 | 59,2 s | 97,4 s | **42,0 tok/s** | 0,875 | 0,900 | ❌ decode −21 %, latencia +15 % |

El cribado con 5 preguntas (`B-t4-lt-base`, `B-t4-lt-fdc-fix`, `B-t4-lt-fdc-fix-1call`) dio lo mismo: 49,9 / 45,1 / 30,3 s (−39 % con 1 intento), respaldo corregido 1,00 en las tres y los datos de `reference` presentes en las 15 respuestas.

### C5 (research_rag), cribado con 5 preguntas

| Etiqueta | Cambio | Mediana | Recuperación | Tiempo LLM | Decode | Completitud | Respaldo | Veredicto |
|---|---|---|---|---|---|---|---|---|
| `B-t4-lt-base` | base | 65,6 s | 43,4 s | 25,4 s | 59,2 tok/s | 1,00 | 0,820 | referencia |
| `B-t4-lt-rerankbatch` | reranker por lotes (CPU) | 58,0 s | 39,7 s | 24,7 s | 59,4 tok/s | 1,00 | 0,900 | ✅ −12 %; aquí sí ayuda, el reranker pesa más en el i7-2600 |
| `B-t4-lt-prefix` | prefijo de evidencia compartido | **55,3 s** | 41,8 s | **19,7 s** | 60,0 tok/s | 1,00 | 0,867 | ✅ −16 %, tiempo LLM −23 % |

Falta validarlos con 20 preguntas: lo hace la prueba 9, abajo.

### Todo junto (prueba 9, `perf-b/combined`), 20 preguntas, 2026-12-04

Los tres arreglos del revisor, 1 intento en C4, prefijo compartido en C5 y reranker por lotes, contra una base del mismo día (`B-t4-cmb-base`).

| Condición | Etiqueta | Mediana | p95 | Tiempo LLM | Recuperación | Decode | Completitud | Respaldo | Veredicto |
|---|---|---|---|---|---|---|---|---|---|
| C4 | `B-t4-cmb-base` | 50,9 s | 80,1 s | 33,8 s | 13,7 s | 53,1 tok/s | 0,775 | 0,900 | referencia |
| C4 | `B-t4-cmb` | **35,0 s** | **48,0 s** | 17,3 s | 13,8 s | 53,6 tok/s | 0,825 | 0,895 | ✅ −31 % mediana, −40 % p95 |
| C5 | `B-t4-cmb-base` | 100,2 s | 170,2 s | 31,6 s | 71,1 s | 58,8 tok/s | 0,750 | 0,783 | referencia |
| C5 | `B-t4-cmb` | **91,5 s** | 162,3 s | 27,9 s | 67,3 s | 59,3 tok/s | 0,700 | 0,825 | ✅ −9 % mediana; −1 pregunta de completitud (q046) |

En C4 repite el resultado de 1 intento. En C5 gana menos que con 5 preguntas porque estas 20 pasan más tiempo recuperando (71 s), y eso solo baja un 5 %. La pregunta que pierde C4 (q034) ya se abstenía en las corridas del día anterior. Detalle en [`RESULTADOS.md`](RESULTADOS.md#prueba-9-los-cambios-que-funcionaron-juntos-c4-y-c5-20-preguntas).

### Todo junto con el 14B (prueba 10), 20 preguntas, 2026-12-04

La prueba 9 con `qwen3:14b-q4_K_M` (9983 MiB, 100 % en GPU), contra una base del 14B del mismo día.

| Condición | Etiqueta | Mediana | p95 | Tiempo LLM | Recuperación | Decode | Completitud | Respaldo | Veredicto |
|---|---|---|---|---|---|---|---|---|---|
| C4 | `B-t4-14b-cmb-base` | 60,0 s | 95,0 s | 50,5 s | 13,9 s | 16,1 tok/s | 0,775 | 1,000 | referencia |
| C4 | `B-t4-14b-cmb` | **51,9 s** | **60,4 s** | 32,9 s | 14,0 s | 16,2 tok/s | 0,825 | 1,000 | ✅ −13 % mediana, −36 % p95 |
| C5 | `B-t4-14b-cmb-base` | 182,3 s | 264,1 s | 92,2 s | 84,9 s | 16,5 tok/s | 0,550 | 0,651 | referencia |
| C5 | `B-t4-14b-cmb` | **167,4 s** | 275,7 s | 94,1 s | 77,5 s | 16,4 tok/s | 0,625 | 0,690 | ✅ −8 %, todo de la recuperación |

El 14B ya escribe más corto a la primera, así que el modo de 1 intento ahorra menos que con el 4B. En C5 el prefijo ahorra 5 s de prefill, pero la combinada genera un 8 % más de tokens y a 16 tok/s eso se come el ahorro. Frente al 4B con la misma rama, el 14B tarda +48 % en C4 (con respaldo 1,00 y sin abstenciones) y +83 % en C5, donde además rinde peor. Detalle en [`RESULTADOS.md`](RESULTADOS.md#prueba-10-la-combinada-con-el-14b-c4-y-c5-20-preguntas).

**4B frente a 14B:** el 4B genera 3,3 veces más rápido y en C5 gana también en calidad (más completitud, sin abstenciones). El 14B solo gana en C4 en respaldo (1,00 frente a 0,90) y sin abstenciones, a cambio de +48 % de tiempo. Recomendación: el 4B con `perf-b/combined`. La comparación completa, que incluye las 50 preguntas del artículo, está en [`RESULTADOS.md`](RESULTADOS.md#4b-frente-a-14b).

**Por qué el 4B rinde mejor en C5:** sobre todo por las abstenciones del 14B. Cuando su auditoría no cubre ninguna faceta, tampoco marca ningún pasaje como relevante, ATLAS vacía la evidencia y la respuesta acaba en abstención (5 de sus 6 abstenciones con 50 preguntas); el 4B, en la misma situación, conserva evidencia. El plan cortado a 256 tokens no es la causa: ATLAS repara el JSON y conserva las facetas. Detalle en [`RESULTADOS.md`](RESULTADOS.md#por-qué-el-4b-rinde-mejor-en-c5).

### Auditoría que conserva la evidencia (prueba 11), 14B, C5, 20 preguntas, 2026-12-07

| Etiqueta | Cambio | Mediana | Abstenciones | Completitud | Respaldo | Veredicto |
|---|---|---|---|---|---|---|
| `B-t4-14b-aud-base` | `perf-b/audit-keep-evidence`, interruptores de la prueba 9 | 197,5 s | 3 | 0,625 | 0,784 | referencia |
| `B-t4-14b-aud` | + `RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY=true` | 226,6 s | **0** | **0,725** | 0,909 | ⚠️ sin abstenciones, pero de 3 respuestas rescatadas solo 1 es correcta |

Solo cambian 5 de las 20 preguntas; las demás son idénticas token a token. De las tres abstenciones rescatadas, q006 queda correcta, q026 dice que la evidencia no menciona la fecha (la métrica la cuenta como completa) y q020 responde mal, confundida por pasajes de otros documentos. No conviene activarlo tal cual; la siguiente idea es conservar solo los mejores pasajes del reranker. Detalle en [`RESULTADOS.md`](RESULTADOS.md#prueba-11-auditoría-que-conserva-la-evidencia-c5-14b-20-preguntas).

### Embeddings en la Quadro P2200

Medido con `measure_embeddings.py` antes de preparar una rama: un `embed_query` tarda 81 ms en la T4 y suma el 0,2 % de la latencia en C4 y el 0,6 % en C5. Moverlos a la Quadro no aporta; no se creó la rama.

### Qué explica cada resultado

- **1 intento:** el decode no cambia (~53 tok/s); la ganancia viene de no hacer la segunda llamada: 834 tokens generados en vez de 1515 y la mitad de prompt. En B, q031 sale correcta con 1 intento ("época de la Colonia… siglo XVI"), a diferencia del Mac.
- **KV q8_0 y flash attention:** Ollama 0.33.0 ya activa flash attention en la T4 (forzarla no cambia ni una respuesta ni la memoria). Toda la caída es de q8_0: igual que en Metal, descuantizar la caché en cada token cuesta más de lo que ahorra con ~5 mil tokens de contexto. Solo serviría para ahorrar VRAM (540 MiB).
- **Ninguna prueba subió el decode:** todas las mejoras vienen de generar menos tokens o recuperar más rápido.
- **Abstenciones:** q020 y q034 se abstienen en todas las variantes de C4; es un problema de recuperación.
- **Combinados no se estorban:** cada cambio toca una parte distinta (llamadas de C4, prefill de C5, reranker), y juntos dan lo mismo que por separado en C4.
- **Siguiente cuello de botella:** la recuperación (~14 s por pregunta en C4, de 40 a 70 s en C5). La prueba 2 (reranker en la T4 por HTTP) es la que más puede ganar.

## Repetir en la configuración B (cliente Zorin + servidor Windows con la T4)

### Ramas para B

Las ramas `perf/*` salen de `feature/claim-mediation` (`d3a9940`). La configuración B usa `874b552` (`frontend/tailwind-v3-no-avx2-fallback`), y en esa base está lo que el cliente necesita:
- el perfil `lan_client`;
- los embeddings servidos por Ollama (`EMBEDDING_BACKEND=ollama`), con los que se indexó `atlas-eval-b`;
- la búsqueda léxica en Postgres.

Con las ramas `perf/*` el agente calcularía embeddings distintos de los del índice, así que **en B se usan las ramas `perf-b/*`**: los mismos cambios portados sobre `874b552`, con los mismos interruptores apagados por defecto.

| Rama para B | Equivale a | Diferencia con la original |
|---|---|---|
| `frontend/tailwind-v3-no-avx2-fallback` | base | es la base: `874b552`, la misma de `B-t4-4b` |
| `perf-b/latency-bench` | `perf/latency-bench` | ninguna; contiene esta carpeta y `06_latency_bench.py` |
| `perf-b/retrieval-gpu` | `perf/retrieval-gpu` | ninguna en el código del reranker |
| `perf-b/first-draft-citations` | `perf/first-draft-citations` | la base no tiene mediación, así que la normalización de números vive en `app/rag/numbers.py` y con 1 intento la ruta directa poda, como ya hacía esta base tras 2 |
| `perf-b/prompt-prefix-cache` | `perf/prompt-prefix-cache` | sin los ajustes de mediación, que esta base no tiene |
| `perf-b/combined` | — | fusión de `retrieval-gpu`, `first-draft-citations` y `prompt-prefix-cache` sobre `874b552`; el único conflicto fue `config.py` (se conservan los dos bloques). Mismo resultado de la suite que la base |
| `perf-b/audit-keep-evidence` | — | `perf-b/combined` + dos interruptores de la auditoría de C5, apagados por defecto: `RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY` (si no marca ningún pasaje relevante, conserva toda la evidencia; prueba 11) y `RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY=N` (conserva solo los N pasajes con mayor relevancia sumada entre facetas; prueba 11b). Suite: 334 pasan + el fallo conocido. |

`perf/llm-backend-llamacpp` no está portada: `874b552` ya trae su propio `llm_client.py` y la fusión no es directa. En el Mac `llama-server` no aportó velocidad.

La suite del backend da el mismo resultado en la base y en las cuatro ramas `perf-b/*`: un único fallo, que ya existe en `874b552` (`test_experimental_branch_defaults_to_ubuntu_t4_and_14b_llm`).

### Preparación en el Zorin

Desde el checkout del repo en el Zorin, sin cambiar de rama:

```bash
cd <ruta-del-repo>
git fetch origin
git worktree add /tmp/atlas-perf-b origin/perf-b/latency-bench      # para el script y el informe
cp -r /tmp/atlas-perf-b/backend/evaluation/paper/latency_tests ~/atlas-latency
ln -s "$PWD/backend/evaluation/paper/results" /tmp/atlas-perf-b/backend/evaluation/paper/results
export EVAL_USER=atlas-eval-b@eval.test                              # índice válido de B; nunca atlas-eval
export EXPECT_OLLAMA=0.33.0                                           # se detiene si Ollama cambia de versión
```

Las ramas se pasan como `origin/<rama>`, así no hace falta crearlas en local. Lanza `~/atlas-latency/run_branch_test.sh` siempre desde el checkout del repo; si no, define `ATLAS_REPO`. Si el virtualenv no está en `.venv` ni en `backend/.venv`, define `ATLAS_VENV`.

El script:
- crea un *worktree* de la rama en `/tmp/atlas-latency-wt/`;
- enlaza `backend/data` y los `.env` del checkout principal y usa su virtualenv;
- escribe los resultados directamente en `backend/evaluation/paper/results/<etiqueta>/` (el *worktree* solo tiene un enlace a esa carpeta), junto con un `env.txt`;
- con `EXPECT_OLLAMA` definido, pasa `--expect-ollama` a `03_run_ablation.py`: no arranca, o se detiene a mitad, si el servidor reporta otra versión.

Si una corrida se corta (Ctrl+C, error, terminal cerrada), lo ya registrado se conserva: al relanzarla con la misma etiqueta continúa donde se quedó.

### Corrida automática con el modelo 4B

Con la preparación hecha y el servidor encendido, primero libera la VRAM en Windows (`ollama stop gemma3:12b` y `ollama stop qwen3:14b-q4_K_M`). Después, en el Zorin y desde el checkout del repo:

```bash
tmux new -s lat
~/atlas-latency/preflight_b.sh
~/atlas-latency/run_all_b.sh 2>&1 | tee -a ~/atlas-latency/run_all_b.log
```

`preflight_b.sh` termina con «Todo listo.» y código 0 si todo está en orden. Comprueba:
- en el servidor: Ollama 0.33.0, el 4B y `qwen3-embedding:0.6b` descargados, ningún otro modelo ocupando VRAM, embeddings de 1024 dimensiones, el 4B al 100 % en GPU con `num_ctx` 8192, y el RTT;
- en el cliente: PostgreSQL, los 20 documentos de `atlas-eval-b`, el virtualenv, el subconjunto, las ramas y si estás dentro de tmux.

`run_all_b.sh` fija `EVAL_USER=atlas-eval-b@eval.test`, `EXPECT_OLLAMA=0.33.0` y `LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M`, y corre las pruebas 1, 3, 4, 5 y 6 (unos 80 min). Al terminar:
- cuenta las ejecuciones con error;
- escribe `informe_B_C4.md` e `informe_B_C5.md` junto al script.

Es reanudable: relánzalo con el mismo comando. Las pruebas 2 y 7 cambian el servidor y se lanzan a mano.

### Pruebas, en orden de prioridad para B

En B la recuperación es el 66 % del tiempo de research, así que primero va el reranker.

| # | Prueba | Comando (`~/atlas-latency/run_branch_test.sh …`) | Cambio en el servidor |
|---|---|---|---|
| 1 | Base C4 y C5 | `origin/frontend/tailwind-v3-no-avx2-fallback B-t4-lt-base C4,C5` | ninguno |
| 2 | Reranker en la T4 por HTTP | `origin/perf-b/retrieval-gpu B-t4-lt-rerank-http C5 RERANKER_BACKEND=http RERANKER_URL=http://<IP-servidor>:8081/v1/rerank` | servir el reranker (ver abajo) |
| 3 | Reranker por lotes en CPU | `origin/perf-b/retrieval-gpu B-t4-lt-rerankbatch C5` | ninguno |
| 4 | Arreglos del revisor | `origin/perf-b/first-draft-citations B-t4-lt-fdc-fix C4 EVIDENCE_NUMBER_NORMALIZATION=true EVIDENCE_CHECK_PARENT_TEXT=true EVIDENCE_ROBUST_SENTENCE_SPLIT=true` | ninguno |
| 5 | Arreglos + 1 intento | igual que 4 + `DIRECT_RAG_MAX_ATTEMPTS=1`, etiqueta `B-t4-lt-fdc-fix-1call` | ninguno |
| 6 | Prefijo compartido | `origin/perf-b/prompt-prefix-cache B-t4-lt-prefix C5 RESEARCH_SHARED_EVIDENCE_PREFIX=true` | ninguno |
| 7 | KV q8_0 en la T4 | `origin/frontend/tailwind-v3-no-avx2-fallback B-t4-lt-kvq8 C4` | `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` y reiniciar Ollama |
| 8 | llama-server en la T4 (opcional) | sin rama portada todavía | `llama-server` con el mismo GGUF |
| 9 | Combinada, 20 preguntas | `~/atlas-latency/run_combined_b.sh` (etiquetas `B-t4-cmb-base` y `B-t4-cmb`, C4 y C5) | ninguno; caché KV en f16 |
| 10 | Combinada con el 14B, 20 preguntas | `MODEL=qwen3:14b-q4_K_M ~/atlas-latency/run_combined_b.sh` (etiquetas `B-t4-14b-cmb-base` y `B-t4-14b-cmb`) | ninguno; el script descarga el 4B tras comprobar la caché |
| 11 | Auditoría que conserva la evidencia, C5, 20 preguntas | `~/atlas-latency/run_audit_b.sh` (etiquetas `B-t4-14b-aud-base`, `B-t4-14b-aud`, `B-t4-aud-base` y `B-t4-aud`) | ninguno; caché KV en f16 |
| 11b | Auditoría que conserva solo los 3 pasajes más centrales, C5, 20 preguntas, 14B | `PREFIX=aud11b VARIANTS=top MODELS=qwen3:14b-q4_K_M ~/atlas-latency/run_audit_b.sh` (etiquetas `B-t4-14b-aud11b-base` y `B-t4-14b-aud11b-top3`) | ninguno; caché KV en f16 |

- **Prueba 2:** sirve el **mismo** cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) en la T4 con un servidor `/rerank` que lo admita, como TEI o Infinity. Así los rankings no cambian. Con otro modelo, por ejemplo un reranker GGUF en `llama-server --reranking`, ya no se compara solo la latencia.
  - `RERANKER_HTTP_SCORES=logit` si el servidor devuelve puntuaciones crudas.
  - `RERANKER_HTTP_SCORES=probability` si devuelve valores en [0, 1].
  - Verifica la escala con una consulta antes de medir.
- **Prueba 7:** se configura en el servidor Windows y se comprueba en `%LOCALAPPDATA%\Ollama\server.log` (`llama_kv_cache: ... K (q8_0)`). Lo explica `docs/OLLAMA_RENDIMIENTO.md` en `perf/ollama-fa-kvq8`. **Al terminar, quita las dos variables y reinicia Ollama**, porque afectan a todo lo que use ese servidor.
- **Prueba 9:** activa a la vez los tres arreglos del revisor, 1 intento en C4 (`DIRECT_RAG_MAX_ATTEMPTS=1`), el prefijo compartido en C5 (`RESEARCH_SHARED_EVIDENCE_PREFIX=true`) y el reranker por lotes (por defecto en esa rama). En C5 el revisor de citas también decide las reparaciones, así que los arreglos pueden ahorrar llamadas allí; por eso se mide junto y no se suma. Unos 90 minutos.
- **Prueba 10:** la 9 con el 14B. La caché KV se comprueba con el 4B (es un ajuste del servidor) y luego se descarga, porque el preflight exige que no haya otros modelos cargados. Unas 3 horas.
- **Prueba 11:** base y variante corren el mismo código (`perf-b/audit-keep-evidence` con los interruptores de la prueba 9); solo cambia `RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY`. Ataca las abstenciones del 14B por la auditoría ([por qué el 4B rinde mejor](RESULTADOS.md#por-qué-el-4b-rinde-mejor-en-c5)). Hay que mirar el respaldo corregido además de la completitud: el riesgo es responder con evidencia floja. La auditoría no es determinista (q005, que el 14B se abstenía el 2026-12-04, se respondió bien en la prueba rápida del 2026-12-07 sin activar el interruptor), así que el efecto se ve en el conjunto, no en una pregunta. Unas 3,5 horas.
- **Prueba 11b:** la 11 con `RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY=3`. Los pasajes se ordenan por la suma de su relevancia en todas las facetas, porque el `score` es relativo dentro de cada faceta (el mejor vale 1,0) y empata mucho; así pesan más los pasajes centrales para la pregunta que el primero de una faceta tangencial. La prueba rápida conviene hacerla con `SMOKE_Q=q020`, la pregunta que la prueba 11 respondió mal. `VARIANTS="top all"` mide además la variante de la prueba 11 el mismo día, para compararlas directamente (unos 75 minutos más). Con el 14B, unas 2 h 30 min.
- **Prueba 8:** necesita portar antes `perf/llm-backend-llamacpp` (ver `docs/LLAMA_SERVER.md` en esa rama). En el Mac el n-gram aceptó solo el 8,7 % de los tokens, así que probablemente tampoco rinda en la T4. Pruébalo solo si sobra tiempo. Para ver la aceptación: `curl -s <IP-servidor>:8080/metrics | grep spec_decode`.

### Informe

```bash
cd /tmp/atlas-perf-b/backend
<ruta-del-repo>/.venv/bin/python evaluation/paper/06_latency_bench.py report B-t4-lt-base B-t4-lt-fdc-fix B-t4-lt-fdc-fix-1call \
  --conditions C4 --dataset ~/atlas-latency/subset5.jsonl
```

Al terminar todas las pruebas: `git worktree remove --force /tmp/atlas-perf-b`.

Revisa también la calidad, respuesta por respuesta, contra la columna `reference` de `runs.jsonl`. Una mediana más baja no basta.
