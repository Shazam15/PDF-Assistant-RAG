# Resultados de las pruebas de latencia

Registro de todas las pruebas de latencia hechas hasta ahora, de lo que se concluye de cada una y de qué conviene activar. Se actualiza con cada prueba nueva. El [diseño del experimento](#diseño-del-experimento) explica cómo se midió y qué límites tiene. Al final hay un [resumen de qué funcionó](#qué-funcionó-y-qué-no). La síntesis de todo, con los cambios al agente que se derivan, está en [`RESUMEN.md`](RESUMEN.md).

Última actualización: 2026-12-09.

## Cómo leer estas cifras

- **Cribado con 5 preguntas** (`subset5.jsonl`: q005, q014, q017, q031, q036), una repetición. Sirve para descartar o priorizar, no para el artículo.
- **Validación con 20 preguntas** (`subset20.jsonl`, igual que `../latency_subset.jsonl`), una repetición. Lo que se adopta se decide aquí.
- **Cada variante se compara con una base medida el mismo día y en las mismas condiciones.** Las cifras de días distintos no son comparables: `B-t4-lt-base` tarda menos de la mitad que `B-t4-4b` del artículo con las mismas preguntas.
- **Decode (tok/s)** es la velocidad de generación de Ollama: `eval_count / eval_duration`, sumado sobre todas las ejecuciones.
- **Prefill (tok/s)** también sale de Ollama, pero cuenta los tokens que reutiliza de su caché de prefijos. Una cifra muy alta (por ejemplo 122 576) significa caché, no velocidad.
- **Calidad**, con dos criterios para el respaldo de afirmaciones:
  - **criterio del artículo:** comprueba cada afirmación contra el fragmento hijo. Penaliza a las variantes que reescriben menos, porque el modelo escribe a partir del pasaje padre;
  - **criterio corregido** (`quality_compare.py --parent`, desde `perf-b/first-draft-citations` con sus interruptores `EVIDENCE_*`): comprueba contra el pasaje padre que vio el modelo. Es el que refleja si la respuesta está respaldada.

Los datos brutos de B están en `evidencia_b/` y los de A en `evidencia_mac/`.

## Diseño del experimento

Diseño de **medidas repetidas (pareado)**, aplicado **un factor a la vez**, con cribado previo y una prueba combinada al final. Es el mismo en A y en B.

### Unidad y variables

- **Unidad experimental:** la pregunta. Las mismas preguntas se responden con la base y con cada variante, así que cada pregunta es su propio control y la comparación es pregunta a pregunta (el desglose de `quality_compare.py`).
- **Variable independiente:** la rama (`perf-b/*`) y sus interruptores, o una variable de entorno del servidor (prueba 7).
- **Variables dependientes:**
  - latencia: mediana y p95 de la ejecución completa;
  - desglose: tiempo de LLM, de recuperación, llamadas al LLM, tokens generados y de prompt;
  - velocidad del modelo: decode y prefill (tok/s);
  - calidad: completitud, respaldo de afirmaciones con los dos criterios, precisión de citas y abstenciones.
- **Condiciones:** C4 (`simple_rag`) y C5 (`research_rag`), analizadas por separado.

### Etapas

1. **Cribado con 5 preguntas** (pruebas 1, 3, 4, 5 y 6): descarta lo que no aporta antes de gastar horas de corrida.
2. **Validación con 20 preguntas** de lo que pasó el cribado (prueba 5 en C4; el prefijo y el reranker por lotes de C5 se validan dentro de la 9).
3. **Un factor a la vez:** cada prueba cambia una sola cosa frente a la base. Cuando una prueba mezclaba dos factores se añadió un control para separarlos: en la prueba 7, flash attention sola frente a flash attention + q8_0.
4. **Prueba combinada** (prueba 9): los factores que funcionaron, juntos, para ver si se suman o se estorban. No es un factorial completo: no se midieron las combinaciones de dos en dos.

### Controles

- **Base del mismo día** en cada sesión (`B-t4-lt-base`, `B-t4-lt20-base`, `B-t4-cmb-base`), porque entre días la latencia absoluta cambió más del doble con el mismo código.
- **Condiciones fijadas y comprobadas antes de cada corrida** (`preflight_b.sh` y los propios scripts): mismo modelo y `num_ctx`, Ollama 0.33.0, modelo al 100 % en GPU, caché KV en f16 comprobada por el tamaño del modelo en `/api/ps`, mismo índice y usuario (`atlas-eval-b`).
- **Sin interferencias en el cliente:** `systemd-inhibit` impide la suspensión durante la corrida.
- **Interruptores registrados:** cada corrida guarda su `env.txt` y `run_meta.json` (rama, commit, variables), copiados en `evidencia_b/`.
- **Dos criterios de calidad**, para no confundir un cambio en la forma de citar con una pérdida real de respaldo (ver [Cómo leer estas cifras](#cómo-leer-estas-cifras)).

### Limitaciones

- **Una sola repetición** por pregunta y variante: no se puede separar el efecto del ruido dentro de una misma pregunta. Ejemplo: q034 contesta o se abstiene según el día con el mismo código.
- **Orden sin aleatorizar:** la base corre siempre primero y la variante después, en bloque. Una deriva del servidor o de la red durante la hora y media de corrida se confundiría con el efecto.
- **Sin prueba estadística:** se dan medianas y diferencias, sin intervalos de confianza ni p-valores. Con 20 preguntas, una pregunta mueve la completitud 0,05, así que diferencias de ese tamaño no son concluyentes.
- **Muestra pequeña y fija:** los subconjuntos de 5 y 20 preguntas no se parecen. Las 20 de C5 pasan mucho más tiempo en recuperación (71 s frente a ~40 s), por eso el −16 % del cribado quedó en −9 % en la prueba 9.
- **Calidad automática:** la revisión manual contra `reference` solo se hizo en el cribado de 5 preguntas.

### Cómo reforzarlo

Repetir cada variante 3 veces o más, intercalar base y variante (o aleatorizar el orden por pregunta), y aplicar una prueba pareada: Wilcoxon de rangos con signo, o *bootstrap* de la diferencia de medianas, con su intervalo de confianza. Multiplica el tiempo de corrida al menos por tres.

## Configuración B

- **Cliente (Zorin):** i7-2600, 4 núcleos, sin GPU. Corre ATLAS, PostgreSQL con pgvector (`pdf_rag_postgres`) y el reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` en CPU.
- **Servidor (Windows):** Xeon 6258R, Tesla T4 de 15 GB (más una Quadro P2200 de 5 GB sin usar). Corre Ollama 0.33.0, lanzado a mano con `C:\ollama-0.33.0\ollama.exe serve`.
- **Modelos:** `qwen3:4b-instruct-2507-q4_K_M` (100 % en GPU, `num_ctx` 8192; el 14B `qwen3:14b-q4_K_M`, también al 100 %, solo en la prueba 10) y embeddings `qwen3-embedding:0.6b` (1024 dimensiones).
- **Índice:** usuario `atlas-eval-b@eval.test`, 20 documentos y 796 fragmentos. No usar `atlas-eval`.
- **Versión de Ollama:** fijada en 0.33.0, porque con 0.34.4 `research_rag` se abstiene. Los scripts se detienen si cambia (`EXPECT_OLLAMA`).
- **Flash attention:** Ollama 0.33.0 ya la activa sola en la T4. Se comprobó en la prueba 7: forzarla da respuestas idénticas a la base.
- **Base del código:** `874b552` (`frontend/tailwind-v3-no-avx2-fallback`). Las variantes son las ramas `perf-b/*`, con sus interruptores apagados por defecto.

### Dónde se va el tiempo (base, 4B)

**C4 (`simple_rag`), 20 preguntas, mediana 51,3 s:**

| Parte | Tiempo por pregunta | % |
|---|---|---|
| Decode: 1515 tokens a 52,9 tok/s | 28,6 s | ~56 % |
| Recuperación: búsqueda + reranker en CPU | 14,2 s | ~28 % |
| Prefill: 10 764 tokens a 3514 tok/s | 3,1 s | ~6 % |
| Resto: verificación, red | ~5 s | ~10 % |

**C5 (`research_rag`), 5 preguntas, mediana 65,6 s:**
- La recuperación se lleva 43,4 s por ejecución (~2/3).
- El LLM se lleva 25,4 s en 7,8 llamadas.
- El decode va a 59,2 tok/s, más rápido que en C4 porque sus llamadas llevan contextos más cortos.

**Consecuencia:** en C4 lo que más pesa es generar tokens. En C5 lo que más pesa es la recuperación, y dentro de ella el reranker en CPU.

## Resultados en B

### Pruebas 1, 3 y 6: base, reranker por lotes y prefijo compartido (C5, 5 preguntas)

Etiquetas `B-t4-lt-base`, `B-t4-lt-rerankbatch` (`perf-b/retrieval-gpu`, con `RERANK_BATCH_SIZE` por defecto) y `B-t4-lt-prefix` (`perf-b/prompt-prefix-cache`, con `RESEARCH_SHARED_EVIDENCE_PREFIX=true`).

| Métrica | base | rerankbatch | prefix |
|---|---|---|---|
| Latencia mediana | 65,6 s | 58,0 s (−12 %) | **55,3 s (−16 %)** |
| Latencia p95 | 114,4 s | 106,9 s (−7 %) | 107,0 s (−6 %) |
| Recuperación / ejecución | 43,4 s | 39,7 s (−9 %) | 41,8 s |
| Tiempo LLM / ejecución | 25,4 s | 24,7 s | **19,7 s (−23 %)** |
| Llamadas LLM | 7,8 | 7,8 | 7,4 |
| Tokens generados / ejecución | 1235 | 1228 | 962 |
| Tokens de prompt / ejecución | 15 257 | 15 252 | 13 244 |
| Decode (tok/s) | 59,2 | 59,4 | 60,0 |
| Completitud | 1,000 | 1,000 | 1,000 |
| Precisión de citas | 1,000 | 1,000 | 1,000 |
| Respaldo, criterio corregido | 0,820 | 0,900 | 0,867 |
| Respaldo, criterio del artículo | 0,669 | 0,695 | 0,638 |
| Abstenciones | 0 | 0 | 0 |

- **Reranker por lotes:**
  - Más rápido en las 5 preguntas, sobre todo en la recuperación: −9 % de media, de 43,4 a 39,7 s.
  - Los rankings y las respuestas casi no cambian (mismos tokens en 4 de 5).
  - En el Mac no ganaba nada (−3 % en la recuperación). En el i7-2600 sí, porque allí el reranker pesa más.
- **Prefijo compartido:**
  - Verify y repair reutilizan la caché KV de la evidencia que ya leyó draft. El tiempo LLM baja un 23 %, sobre todo porque se generan menos tokens.
  - El prefill era solo de 3–7 s por ejecución, así que lo que ahorra en la T4 es menor que en el Mac.
  - La calidad se mantiene con el criterio corregido.
- **Pendiente:** validarlos con 20 preguntas en C5. Con 5 preguntas, la diferencia entre −12 % y −16 % está dentro del ruido.

### Pruebas 4 y 5: arreglos del revisor y un solo intento (C4)

Rama `perf-b/first-draft-citations`:
- **fdc-fix** activa `EVIDENCE_NUMBER_NORMALIZATION`, `EVIDENCE_CHECK_PARENT_TEXT` y `EVIDENCE_ROBUST_SENTENCE_SPLIT`;
- **fdc-fix-1call** añade `DIRECT_RAG_MAX_ATTEMPTS=1`.

**Cribado con 5 preguntas** (`B-t4-lt-*`):

| Métrica | base | fdc-fix | fdc-fix-1call |
|---|---|---|---|
| Latencia mediana | 49,9 s | 45,1 s (−10 %) | **30,3 s (−39 %)** |
| Latencia p95 | 71,0 s | 71,4 s | 42,1 s (−41 %) |
| Tiempo LLM / ejecución | 32,2 s | 31,7 s | 12,6 s (−61 %) |
| Tokens generados / ejecución | 1541 | 1514 | 667 |
| Decode (tok/s) | 52,5 | 52,4 | 53,1 |
| Completitud | 1,000 | 1,000 | 1,000 |
| Respaldo, criterio corregido | 1,00 | 1,00 | 1,00 |
| Respaldo, criterio del artículo | 0,800 | 0,645 | 0,611 |

En las 15 respuestas aparecen los datos de la columna `reference`; se revisaron una por una.

**Validación con 20 preguntas** (`B-t4-lt20-*`):

| Métrica | base | fdc-fix | fdc-fix-1call |
|---|---|---|---|
| Latencia mediana | 51,3 s | 55,6 s (+9 %) | **36,2 s (−29 %)** |
| Latencia p95 | 75,4 s | 73,2 s | **48,9 s (−35 %)** |
| Llamadas LLM | 2,00 | 1,95 | 1,00 |
| Tiempo LLM / ejecución | 31,7 s | 31,8 s | 18,6 s (−41 %) |
| Recuperación / ejecución | 14,2 s | 14,1 s | 13,8 s |
| Tokens generados / ejecución | 1515 | 1522 | 834 |
| Tokens de prompt / ejecución | 10 764 | 10 457 | 5320 |
| Decode (tok/s) | 52,9 | 53,0 | 53,3 |
| Completitud | 0,875 | 0,875 | 0,875 |
| Precisión de citas | 1,000 | 1,000 | 1,000 |
| Respaldo, criterio corregido | 0,900 | 0,900 | 0,895 |
| Respaldo, criterio del artículo | 0,800 | 0,635 | 0,625 |
| Abstenciones | 2 (q020, q034) | 2 | 2 |
| Errores | 0 | 0 | 0 |

- **1 intento** baja la latencia un 29 % sin perder calidad:
  - es más rápido o igual en las 20 preguntas;
  - la completitud es la misma en todas;
  - el respaldo corregido solo baja en q041 (0,90).
- **La ganancia no viene de generar más rápido:** el decode es el mismo (~53 tok/s). Viene de no hacer la segunda llamada, con lo que se generan 834 tokens en vez de 1515 y se procesa la mitad del prompt.
- **q031:** en el Mac, el modo de 1 intento la fallaba ("siglo XIX" en vez de "época colonial"). En B, con 20 preguntas, la respuesta de 1 intento es correcta ("época de la Colonia… inicio del siglo XVI").
- **Los arreglos solos no bajan la latencia:** el −10 % del cribado era ruido, y con 20 preguntas sale +9 %. Su utilidad es otra: evitan falsos positivos del revisor y hacen seguro el modo de 1 intento.
- **Las abstenciones son de recuperación:** q020 y q034 se abstienen en todas las variantes, no por ningún cambio probado.
- **Limitación:** con 20 preguntas la calidad se midió con las métricas automáticas. La revisión manual contra `reference` solo se hizo en el cribado de 5.

### Prueba 7: caché KV en q8_0 y flash attention (C4, 20 preguntas)

Variables de entorno del servidor, sin cambios en el código. Rama base.
- **`B-t4-lt20-kvq8`:** `OLLAMA_FLASH_ATTENTION=1` y `OLLAMA_KV_CACHE_TYPE=q8_0`.
- **`B-t4-lt20-fa`:** solo `OLLAMA_FLASH_ATTENTION=1`, con la caché en f16, para separar los dos efectos.
- **Verificación:** con q8_0, el 4B ocupa 3154 MiB en vez de 3694 (540 MiB menos, lo esperado). `run_kvq8_b.sh` lo comprueba antes de correr.

| Métrica | base | solo flash attention | flash attention + q8_0 |
|---|---|---|---|
| Decode (tok/s) | 52,9 | 52,9 | **42,0 (−21 %)** |
| Latencia mediana | 51,3 s | 51,6 s | 59,2 s (+15 %) |
| Latencia p95 | 75,4 s | 74,6 s | 97,4 s (+29 %) |
| Tiempo LLM / ejecución | 31,7 s | 31,7 s | 41,6 s (+31 %) |
| Prefill (tok/s) | 3514 | 3511 | 3370 |
| Tokens generados / ejecución | 1515 | 1515 | 1616 |
| Completitud | 0,875 | 0,875 | 0,875 |
| Respaldo, criterio corregido | 0,900 | 0,900 | 0,900 |
| Memoria del 4B (`num_ctx` 8192) | 3694 MiB | 3694 MiB | 3154 MiB |

- **Flash attention ya estaba activa.** Con solo flash attention, las 20 respuestas son idénticas a la base, palabra por palabra, y la memoria es la misma.
- **q8_0 frena el decode un 21 %** en todas las preguntas, de las más cortas a las más largas. En el Mac la caída fue del 19 %. Ahorrar lectura de memoria en la caché no compensa el coste de descuantizarla en cada token, con contextos de unos 5 mil tokens.
- **La calidad no cambia,** aunque las respuestas ya no son idénticas: q8_0 altera un poco la generación (+7 % de tokens).
- **Solo serviría para ahorrar memoria** (540 MiB), por ejemplo si un modelo mayor o un contexto más largo no cupieran en la GPU.

### Prueba 9: los cambios que funcionaron, juntos (C4 y C5, 20 preguntas)

Rama `perf-b/combined` (`17bb00a`): `874b552` + `perf-b/retrieval-gpu` + `first-draft-citations` + `prompt-prefix-cache`. Interruptores: los tres `EVIDENCE_*=true`, `DIRECT_RAG_MAX_ATTEMPTS=1` y `RESEARCH_SHARED_EVIDENCE_PREFIX=true`; el reranker por lotes (`RERANK_BATCH_SIZE=32`) viene activo por defecto. Servidor sin cambios: flash attention (ya activa) y caché KV en f16 (3694 MiB comprobados antes de correr). Base del mismo día: `B-t4-cmb-base`. Script: `run_combined_b.sh`; informes en `evidencia_b/informe_B_cmb_C4.md` y `informe_B_cmb_C5.md`.

| Métrica | C4 base | C4 combinada | C5 base | C5 combinada |
|---|---|---|---|---|
| Latencia mediana | 50,9 s | **35,0 s (−31 %)** | 100,2 s | **91,5 s (−9 %)** |
| Latencia p95 | 80,1 s | 48,0 s (−40 %) | 170,2 s | 162,3 s (−5 %) |
| Llamadas LLM / ejecución | 2,00 | 1,00 | 7,80 | 7,65 |
| Tiempo LLM / ejecución | 33,8 s | 17,3 s (−49 %) | 31,6 s | 27,9 s (−12 %) |
| Recuperación / ejecución | 13,7 s | 13,8 s | 71,1 s | 67,3 s (−5 %) |
| Tokens generados / ejecución | 1623 | 757 | 1557 | 1418 |
| Tokens de prompt / ejecución | 10763 | 5320 | 16378 | 15146 |
| Decode (tok/s) | 53,1 | 53,6 | 58,8 | 59,3 |
| Completitud | 0,775 | 0,825 | 0,750 | 0,700 |
| Respaldo, criterio corregido | 0,900 | 0,895 | 0,783 | 0,825 |
| Respaldo, criterio del artículo | 0,850 | 0,615 | 0,678 | 0,619 |
| Abstenciones | 1 | 2 | 0 | 0 |

- **C4 repite lo de la prueba 5:** −31 % de mediana y −40 % de p95, con la mitad de tokens generados y de prompt. El respaldo corregido no cambia (0,900 → 0,895). La caída con el criterio del artículo es la misma que en la prueba 5 y se explica igual: la respuesta de 1 intento cita el pasaje padre, no el fragmento hijo.
- **Completitud en C4:** la combinada gana q021 y q026 y pierde q034, que se abstiene. q034 ya se abstenía en `B-t4-lt20-base` y en `B-t4-lt20-fdc-fix-1call`; hoy la base la contestó. Es una pregunta frontera de recuperación, no un efecto del cambio. La base de hoy (0,775) también sale por debajo de la de ayer (0,875) con el mismo código.
- **C5 gana menos de lo estimado:** −9 % frente al −16 % del prefijo y el −12 % del reranker con 5 preguntas. Las 20 preguntas tienen más recuperación (71 s frente a ~40 s con 5), y ese tiempo solo baja un 5 %. El ahorro de LLM sí se mantiene (−12 %).
- **Calidad en C5:** el respaldo corregido sube (0,783 → 0,825). La completitud baja de 0,75 a 0,70 por una sola pregunta, q046: la combinada responde con respaldo 1,00 pero sin citar el pasaje gold. Con 20 preguntas, una pregunta es 0,05; no es una tendencia.
- **El decode no cambia** (53,1 → 53,6 en C4; 58,8 → 59,3 en C5), como se esperaba: ningún cambio toca el modelo ni el servidor.
- **Los efectos no se anulan entre sí:** cada cambio actúa en una parte distinta (llamadas de C4, prefill de C5, reranker) y combinados dan lo mismo que por separado en C4 y algo menos en C5.

### Prueba 10: la combinada con el 14B (C4 y C5, 20 preguntas)

La misma prueba 9 con `qwen3:14b-q4_K_M`: `MODEL=qwen3:14b-q4_K_M run_combined_b.sh`, etiquetas `B-t4-14b-cmb-base` y `B-t4-14b-cmb`, base del mismo día. El 14B ocupa 9983 MiB con `num_ctx` 8192 y está al 100 % en GPU. La caché KV se comprobó en f16 con el 4B como referencia (es un ajuste del servidor) y después se descargó el 4B. 0 errores en las 80 ejecuciones.

| Métrica | C4 base | C4 combinada | C5 base | C5 combinada |
|---|---|---|---|---|
| Latencia mediana | 60,0 s | **51,9 s (−13 %)** | 182,3 s | **167,4 s (−8 %)** |
| Latencia p95 | 95,0 s | 60,4 s (−36 %) | 264,1 s | 275,7 s (+4 %) |
| Llamadas LLM / ejecución | 1,85 | 1,00 | 6,80 | 6,55 |
| Tiempo LLM / ejecución | 50,5 s | 32,9 s (−35 %) | 92,2 s | 94,1 s (+2 %) |
| — prefill / decode | — | — | 17,4 / 74,7 s | 12,6 / 81,5 s |
| Recuperación / ejecución | 13,9 s | 14,0 s | 84,9 s | 77,5 s (−9 %) |
| Tokens generados / ejecución | 657 | 381 | 1235 | 1334 |
| Decode (tok/s) | 16,1 | 16,2 | 16,5 | 16,4 |
| Completitud | 0,775 | 0,825 | 0,550 | 0,625 |
| Respaldo, criterio corregido | 1,000 | 1,000 | 0,651 | 0,690 |
| Respaldo, criterio del artículo | 1,000 | 0,759 | 0,562 | 0,531 |
| Abstenciones | 0 | 0 | 5 | 4 |

- **El 14B genera 3,3 veces más lento que el 4B** (16 frente a 53–59 tok/s), y ningún cambio lo altera. Es lo esperable: lee unos 9 GB de pesos por token en vez de ~2,5 GB.
- **En C4 el modo de 1 intento ahorra menos que con el 4B (−13 % frente a −31 %),** porque el 14B ya escribe mejor a la primera. La base resuelve el 15 % en una llamada y genera 657 tokens, frente a los 1623 del 4B. Aun así, el tiempo de LLM baja un 35 % y la p95 un 36 %. La calidad no empeora: respaldo corregido 1,00 en las dos y una pregunta más completa (q006).
- **En C5 toda la ganancia es de la recuperación** (−9 %, el reranker por lotes). El prefijo compartido sí ahorra prefill (de 17,4 a 12,6 s), pero la combinada generó un 8 % más de tokens, y a 16 tok/s eso cuesta ~7 s de decode, que se comen el ahorro. Con el 4B el decode es tan rápido que esa diferencia no se notaba.
- **La calidad en C5 mejora algo:** completitud de 0,550 a 0,625, respaldo corregido de 0,651 a 0,690 y una abstención menos. Son 1–2 preguntas de 20, dentro del ruido de una sola repetición.

La comparación completa entre los dos modelos está en [4B frente a 14B](#4b-frente-a-14b).

### 4B frente a 14B

Compara los dos generadores con los datos ya medidos: las pruebas 9 y 10 (mismas 20 preguntas, mismo día) y las corridas del artículo `B-t4-4b` y `B-t4-14b` (50 preguntas). La calidad del artículo se recalculó con `quality_compare.py`, con los dos criterios, desde `perf-b/combined`.

**Hardware y velocidad** (T4, Ollama 0.33.0, `num_ctx` 8192):

| | 4B (`qwen3:4b-instruct-2507-q4_K_M`) | 14B (`qwen3:14b-q4_K_M`) |
|---|---|---|
| Memoria en GPU | 3694 MiB | 9983 MiB |
| Decode | 53 tok/s (C4), 59 tok/s (C5) | 16 tok/s |
| Tokens generados en C4 (base) | 1623 | 657 |

El 14B lee unos 9 GB de pesos por token en vez de ~2,5 GB, y por eso genera 3,3 veces más lento. A cambio, escribe respuestas más cortas.

**Mismas 20 preguntas, mismo día** (pruebas 9 y 10):

| | 4B base | 14B base | 4B combinada | 14B combinada |
|---|---|---|---|---|
| **C4: latencia mediana** | 50,9 s | 60,0 s | **35,0 s** | 51,9 s |
| C4: completitud | 0,775 | 0,775 | 0,825 | 0,825 |
| C4: respaldo corregido | 0,900 | **1,000** | 0,895 | **1,000** |
| C4: abstenciones | 1 | **0** | 2 | **0** |
| **C5: latencia mediana** | 100,2 s | 182,3 s | **91,5 s** | 167,4 s |
| C5: completitud | **0,750** | 0,550 | **0,700** | 0,625 |
| C5: respaldo corregido | **0,783** | 0,651 | **0,825** | 0,690 |
| C5: abstenciones | **0** | 5 | **0** | 4 |

**Las 50 preguntas del artículo** (`B-t4-4b` y `B-t4-14b`), solo calidad:

| | 4B C4 | 14B C4 | 4B C5 | 14B C5 |
|---|---|---|---|---|
| Completitud | **0,847** | 0,767 | **0,757** | 0,690 |
| Respaldo corregido | 0,920 | **0,990** | 0,770 | **0,790** |
| Respaldo, criterio del artículo | 0,900 | **1,000** | 0,662 | **0,696** |
| Abstenciones | 3 | **0** | **2** | 6 |

Las latencias de esa corrida no sirven para comparar los dos modelos. El 4B quedó cargado solo al 94 % en GPU (3,35 de 3,56 GB, según su `environment.md`): el decode bajó a 24 tok/s y C4 tardó 122 s de mediana, frente a los 51 s de hoy con el 4B al 100 %. Esa carga parcial explica por qué en el artículo el 14B parece más rápido en C4 (66,5 s).

**Conclusiones:**
- **C4:** el 14B da respuestas mejor respaldadas (0,99–1,00 frente a 0,90–0,92) y no se abstiene. Encuentra igual o menos pasajes clave, y con la rama combinada tarda unos 17 s más por pregunta (+48 %).
- **C5:** el 4B gana en casi todo. Tarda casi la mitad, tiene más completitud y menos abstenciones; el respaldo es claramente mejor con 20 preguntas y parecido con 50 (0,77 frente a 0,79). Con unas 7 llamadas al LLM por pregunta, el decode lento del 14B se nota mucho y el modelo grande no compensa en calidad.
- **Los cambios de latencia rinden más con el 4B** (C4 −31 % frente a −13 %), porque genera más tokens y hay más que recortar.
- **Recomendación:** el 4B con `perf-b/combined` por defecto. El 14B solo en C4, si importa más el respaldo que el tiempo.
- **Límites:** una repetición por pregunta, métricas de calidad automáticas, y las bases de cada modelo se midieron en sesiones distintas.

### Por qué el 4B rinde mejor en C5

Investigación sobre los datos ya medidos, con `failure_analysis.py`: para cada pregunta compara las trazas de los dos modelos (planificación, rondas, auditoría, evidencia entregada, poda y abstención) y clasifica cada fallo de completitud. Con `--replay-plan` repite además la llamada de planificación con cada modelo. Informes: `evidencia_b/fallos_C5_4b_14b_cmb.md` (20 preguntas, rama combinada) y `evidencia_b/fallos_C5_4b_14b_paper_replay.md` (50 preguntas del artículo, con la planificación repetida el 2026-12-07, caché KV en f16).

**Tipos de resultado en C5:**

| Tipo | 4B (20) | 14B (20) | 4B (50) | 14B (50) |
|---|---|---|---|---|
| Correcta (gold citado) | 14 | 12 | 37 | 33 |
| Parcial | 0 | 1 | 2 | 3 |
| Abstención: la auditoría descartó toda la evidencia | 0 | **4** | 2 | **5** |
| Abstención por poda | 0 | 0 | 0 | 1 |
| Gold no entregado a la respuesta | 5 | 3 | 7 | 4 |
| Gold entregado pero no citado | 1 | 0 | 2 | 4 |

#### Causa principal: la auditoría del 14B vacía la evidencia

Tras recuperar, el modelo audita qué facetas están cubiertas y qué pasajes son relevantes, y `audit_node` (`research_agent.py`) se queda solo con esos pasajes. Si la auditoría no cubre ninguna faceta y no marca ningún pasaje, `_audit_research_coverage` (`agent.py`) devuelve una lista vacía: la evidencia queda vacía, no se redacta nada y la respuesta acaba en abstención.

| Auditoría sin ninguna faceta cubierta | 4B (20) | 14B (20) | 4B (50) | 14B (50) |
|---|---|---|---|---|
| Casos | 5 | 4 | 13 | 5 |
| … y aun así conserva evidencia y redacta | **5** | 0 | **11** | 0 |

El 4B, aunque declare que nada está cubierto, sigue nombrando pasajes relevantes. Es incoherente, pero eso le salva la respuesta. El 14B es coherente y lo descarta todo. Es la causa de 4 de sus 4 abstenciones con 20 preguntas y de 5 de 6 con 50.

#### Hipótesis descartada: el plan cortado por longitud

El plan de C5 (`build_research_plan`) tiene un límite de 256 tokens (`RETRIEVAL_PLANNER_MAX_TOKENS`, sin justificación documentada; entró en `b9dc562`). El del 14B llega al límite en el 60–66 % de las preguntas, frente al 28–30 % del 4B, y con el plan cortado la completitud del 14B cae a 0,56, frente a 0,94 cuando no se corta. Parecía que el plan cortado se perdía y ATLAS pasaba al plan de reserva (una sola faceta con la pregunta literal). La repetición lo descarta:

| Planificación repetida (50 preguntas) | 4B | 14B |
|---|---|---|
| Salida cortada por longitud | 19 | 32 |
| … con el corte dentro de las facetas | 0 | 2 |
| Plan que ATLAS puede leer | 48 | **50** |
| Plan de reserva | 2 | 0 |
| Facetas usadas (media) | 3,2 | 4,6 |

- **ATLAS no pierde el plan cortado.** Lee la salida con el `PydanticOutputParser` de LangChain, que repara JSON incompleto y tolera caracteres sobrantes. El corte cae casi siempre en `deliverables` o `constraints`, después de las facetas.
- **El que cae al plan de reserva es el 4B,** en 2 preguntas, por JSON ilegible.
- **Subir `RETRIEVAL_PLANNER_MAX_TOKENS` no arreglaría nada.** Además, con el 14B haría falta subir también `RETRIEVAL_PLANNER_TIMEOUT_SECONDS` (30 s): 512 tokens a 16 tok/s son unos 32 s, y si salta el tiempo máximo ATLAS sí cae al plan de reserva.
- **Corrección:** la primera versión de la repetición comprobaba el JSON de forma estricta y marcaba como perdidos 33 planes del 14B. Era un error del análisis, no de ATLAS. El script ya usa el mismo parser.

#### El número de facetas mide sobre todo la dificultad

El 14B divide la pregunta en 5 facetas en 44 de las 50 preguntas; el 4B, en 22. Sobre las mismas preguntas:

| Grupo de preguntas | N.º | Completitud 4B | Completitud 14B | Abstenciones 4B / 14B |
|---|---|---|---|---|
| 4B pocas facetas (1–2), 14B muchas (5) | 21 | 0,88 | 0,83 | 0 / 1 |
| Los dos muchas | 23 | 0,58 | 0,52 | 2 / 4 |
| Los dos pocas | 6 | 1,00 | 0,83 | 0 / 1 |

Los dos modelos van peor en las preguntas que ambos dividen en muchas facetas: son las difíciles. Descomponer de más le cuesta poco al 14B (0,05 de completitud, menos de una pregunta de 21). Eso explica también la correlación con el plan cortado: los planes que no se cortan son los de preguntas fáciles.

**Conclusión:** la diferencia en C5 viene sobre todo de las abstenciones del 14B, causadas por cómo ATLAS usa su auditoría, no de que el 14B entienda peor. El resto de la diferencia de completitud es pequeña (0,05–0,17 según el grupo) y repartida, y con una sola repetición puede ser en parte ruido. La prueba siguiente sería conservar la evidencia cuando la auditoría no marca ningún pasaje (un cambio en `_audit_research_coverage`), medido con los dos modelos.

### Prueba 11: auditoría que conserva la evidencia (C5, 14B, 20 preguntas)

Rama `perf-b/audit-keep-evidence` (`2c50b6e` = `perf-b/combined` + `RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY`). Base y variante corren el mismo código con los interruptores de la prueba 9; solo cambia el nuevo interruptor. Etiquetas `B-t4-14b-aud-base` y `B-t4-14b-aud`, 2026-12-07, caché KV en f16, 0 errores. Solo se corrió el 14B. Script: `run_audit_b.sh`; informes en `evidencia_b/informe_B_14b_aud_C5.md` y `evidencia_b/fallos_C5_aud_14b.md`.

| Métrica | base | conserva la evidencia |
|---|---|---|
| Latencia mediana | 197,5 s | 226,6 s (+15 %) |
| Latencia p95 | 282,5 s | 310,2 s (+10 %) |
| Llamadas LLM / ejecución | 6,55 | 7,25 |
| Tokens de prompt / ejecución | 15 355 | 18 284 |
| Tokens generados / ejecución | 1538 | 1756 |
| Decode (tok/s) | 16,2 | 16,2 |
| Abstenciones | 3 | **0** |
| Completitud | 0,625 | **0,725** |
| Respaldo, criterio corregido | 0,784 | 0,909 |
| Respaldo, criterio del artículo | 0,626 | 0,670 |
| Pasajes entregados (media) | 2,9 | 3,8 |
| Documentos distintos (media) | 1,3 | 1,8 |

- **El interruptor solo actúa en 5 de las 20 preguntas** (q005, q006, q020, q026, q049): las que tuvieron alguna auditoría sin pasajes relevantes. Las otras 15 dan exactamente la misma respuesta, token a token. Dentro de una sesión la corrida es determinista; la variación entre días (q005 se abstuvo el 2026-12-04 y no esta vez) viene de otra parte.
- **Elimina las 3 abstenciones por la auditoría,** pero las respuestas rescatadas son desiguales. Revisadas a mano contra `reference`:
  - **q006, correcta y completa:** 974 casos confirmados (86 con signos de alarma, 881 sin ellos, 6 graves) y 3 defunciones.
  - **q026, abstención disfrazada:** dice que los fragmentos no mencionan la fecha de inauguración. La métrica la cuenta como completa porque cita páginas del documento gold, pero no responde.
  - **q020, incorrecta:** responde con un margen de reducción del consumo del 30–40 % cuando la referencia es un aumento del 15 % por efecto rebote. Conservar toda la evidencia le trajo 10 pasajes de 6 documentos, varios ajenos a la pregunta (dolarización, canal, sismos), y el modelo contestó a otra cosa con buena apariencia de respaldo.
- **En las otras dos (q005, q049) la calidad no cambia,** pero tardan 60–150 s más: una auditoría de la primera ronda no marcó pasajes, se conservó la evidencia y la redacción recibió más texto.
- **La subida del respaldo es en parte mecánica.** Las abstenciones puntúan 0 en respaldo, y las tres rescatadas puntúan 1,00, 1,00 y 0,50. En las 17 preguntas respondidas por las dos el respaldo no cambia. La completitud sube 0,10 (dos preguntas), pero solo una de esas mejoras es una respuesta correcta (q006).
- **La latencia sube porque responde en vez de abstenerse** y porque la redacción recibe más pasajes (+19 % de tokens de prompt).

**Conclusión:** el diagnóstico se confirma: las abstenciones del 14B venían de la auditoría, y sin ella desaparecen. Pero conservar *toda* la evidencia es un arreglo demasiado tosco: de tres abstenciones rescatadas, una se convierte en respuesta correcta, otra en una abstención con otras palabras y otra en una respuesta incorrecta. Para un asistente de investigación, abstenerse es mejor que contestar mal, así que **no conviene activarlo tal cual**. Lo razonable sería conservar solo los mejores pasajes del reranker (por ejemplo, 3–5) en vez de todos, para rescatar casos como q006 sin meter el ruido que confundió a q020. El 4B no se midió: casi nunca entra en este caso.

### Embeddings en la Quadro P2200 (medición previa)

Con `measure_embeddings.py` se midió cuánto pesan los embeddings antes de preparar una rama que los sirviera desde la Quadro.

| Medición | Resultado |
|---|---|
| Un `embed_query` suelto (T4) | 80,6 ms de mediana, 102,5 ms de p95 |
| RTT de red al servidor | 5,6 ms |
| C4 (3 preguntas) | 1 embedding por pregunta: 0,24 s de 112 s, **0,2 %** de la latencia |
| C5 (3 preguntas) | 2–9 embeddings por pregunta: 1,32 s de 212 s, **0,6 %** de la latencia |

**Conclusión:** no vale la pena. Aunque fueran instantáneos, se ganarían de 0,1 a 0,7 s por pregunta, dentro del ruido. Además, la P2200 es más lenta que la T4, y Ollama no permite fijar un modelo a una GPU: haría falta una segunda instancia (`CUDA_VISIBLE_DEVICES`, otro puerto) y código nuevo para una URL de embeddings separada. La rama `perf-b/embeddings-gpu` no se creó.

### Pendientes en B

| # | Prueba | Estado |
|---|---|---|
| 2 | Reranker en la T4 por HTTP (`perf-b/retrieval-gpu`, `RERANKER_BACKEND=http`) | Sin hacer. Es la que más podría ganar en C5, donde la recuperación es ~2/3 del tiempo. Requiere servir el mismo cross-encoder en el servidor (TEI o Infinity). |
| 11b | Auditoría que conserva solo los pasajes más centrales cuando no marca ninguno (`RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY=3`, mayor relevancia sumada entre facetas), C5 con el 14B | Preparada (`run_audit_b.sh` con `PREFIX=aud11b VARIANTS=top`; rama `perf-b/audit-keep-evidence`, `83d3648`), sin correr: falta la prueba rápida, el servidor estaba apagado. Busca rescatar respuestas como q006 sin el ruido que confundió a q020 en la [prueba 11](#prueba-11-auditoría-que-conserva-la-evidencia-c5-14b-20-preguntas). |
| 8 | `llama-server` en la T4 | No portado. En el Mac no aportó velocidad y el n-gram especulativo casi no acertó. |

## Resultados en A (Mac M1 8 GB), resumen

Ollama 0.40.18, 5 preguntas, ramas `perf/*` sobre `d3a9940`. Detalle en `README.md` y `evidencia_mac/`.

| Prueba | Resultado | Veredicto |
|---|---|---|
| Caché KV q8_0 | decode de 15,5 a 12,5 tok/s, latencia +14 % | ❌ |
| Arreglos del revisor | 138 s frente a 146 s, sin falsos positivos numéricos | ✅ como requisito del modo de 1 intento |
| Arreglos + 1 intento | 65 s frente a 146 s (−55 %); 4/5 correctas (q031) | ⚠️ en A; ✅ en B con 20 preguntas |
| Normalización + 1 intento, sin los demás arreglos | 91 s; 2/5 correctas | ❌ la poda rompía respuestas |
| Prefijo compartido (C5) | 84 s frente a 98 s (−15 %); el prefill de verify baja de 55 a 14 s | ✅ |
| Reranker por lotes (C5) | sin cambio (recuperación −3 %) | ➖ pensado para B |
| `llama-server` con el mismo GGUF | 139 s frente a 146 s, respuestas idénticas | ➖ |
| + decodificación especulativa n-gram | aceptación del 8,7 %, decode sin cambio | ❌ |
| Keep-alive del resumidor | recargar el modelo tras una ingesta cuesta ~1 s | ✅ en A; no aplica a B |

## Conclusiones

1. **Lo que más baja la latencia es generar menos tokens, no generarlos más rápido.** El decode estuvo en ~53 tok/s (C4) y ~59–60 tok/s (C5) en todas las variantes de código. Las mejoras vinieron de evitar llamadas y tokens: 1 intento (−29 % con 20 preguntas) y prefijo compartido (−23 % de tiempo LLM en C5).
2. **Ninguna prueba subió el decode.** La única que lo cambió, q8_0, lo bajó. En la T4, con el 4B y Ollama 0.33.0, el decode está cerca de lo que da este motor: unos 53 tok/s frente a un techo teórico de ~125 tok/s, que es el ancho de banda (320 GB/s) entre los ~2,5 GB de pesos.
3. **Flash attention ya viene activa** en esta versión de Ollama sobre la T4. No hay que configurar nada, y forzarla no cambia ni una respuesta.
4. **La recuperación es el siguiente cuello de botella:** ~14 s por pregunta en C4 y de 40 a 70 s en C5, según las preguntas. El reranker por lotes rasca un 5–9 %, y llevarlo a la GPU (prueba 2) es lo que más puede ganar en C5.
5. **Los embeddings no importan** (0,2–0,6 % de la latencia). La Quadro no aporta.
6. **Para medir la calidad de variantes que reescriben menos hace falta el criterio corregido.** Con el del artículo, el modo de 1 intento parece perder respaldo (0,80 → 0,63), pero contra el pasaje que vio el modelo está igual (0,90 → 0,895).
7. **Comparar solo con una base del mismo día:** entre sesiones, la latencia absoluta cambió más del doble con el mismo código.
8. **Los cambios se suman sin estorbarse (prueba 9):** juntos dan C4 −31 % y C5 −9 % con 20 preguntas, el decode igual y el respaldo corregido igual o mejor.
9. **El 4B es mejor opción que el 14B** salvo en C4 si prima el respaldo ([4B frente a 14B](#4b-frente-a-14b)): 3,3 veces más rápido generando, igual o mejor completitud y menos abstenciones en C5. Con el 14B los cambios también rinden menos (prueba 10): C4 −13 % y C5 −8 %, sin perder calidad. Con un decode de 16 tok/s, cualquier token extra pesa tres veces más, y el 14B ya escribe más corto; ahorrar llamadas sigue funcionando, pero el prefijo compartido no compensa. Para este flujo, el 4B con la rama combinada es la mejor opción en C5; en C4 el 14B solo compensa si importa más el respaldo que el tiempo.
10. **El 14B pierde en C5 sobre todo por abstenciones, no por entender peor** ([por qué el 4B rinde mejor](#por-qué-el-4b-rinde-mejor-en-c5)): cuando su auditoría no cubre ninguna faceta, ATLAS vacía la evidencia y se abstiene (5 de sus 6 abstenciones con 50 preguntas). El límite de 256 tokens del plan no es la causa: ATLAS repara el JSON cortado y conserva las facetas.
11. **Vaciar la evidencia era la causa, pero conservarla toda no es el arreglo (prueba 11):** con el 14B desaparecen las 3 abstenciones y la completitud sube de 0,625 a 0,725, pero de las tres respuestas rescatadas solo una es correcta; otra es una abstención con otras palabras y otra es incorrecta, confundida por pasajes ajenos. Las métricas automáticas exageran la mejora: cuentan como completa una respuesta que no responde.

## Qué funcionó y qué no

✅ mejora · ➖ sin efecto apreciable · ❌ empeora · ⏳ sin medir en B

| Cambio | Cómo se activa | Latencia (tiempo) | Decode (tok/s) | Calidad | Recomendación |
|---|---|---|---|---|---|
| **Todo junto (`perf-b/combined`)** | los cinco interruptores de la prueba 9 | ✅ C4 −31 % mediana, −40 % p95; C5 −9 % mediana (20 preguntas) | ➖ 53,6 / 59,3 frente a 53,1 / 58,8 | ✅ respaldo corregido 0,895 frente a 0,900 (C4) y 0,825 frente a 0,783 (C5) | **Usar esta rama** |
| Todo junto con el 14B | lo mismo con `qwen3:14b-q4_K_M` (prueba 10) | ✅ C4 −13 % mediana, −36 % p95; C5 −8 % mediana, todo de la recuperación | ➖ 16,2 / 16,4 frente a 16,1 / 16,5 | ✅ respaldo corregido 1,00 (C4) y 0,690 frente a 0,651 (C5) | Usar la rama también con el 14B; en C5 rinde más el 4B |
| **Arreglos del revisor + 1 intento** | `perf-b/first-draft-citations` con los tres `EVIDENCE_*=true` y `DIRECT_RAG_MAX_ATTEMPTS=1` | ✅ C4 −29 % mediana, −35 % p95 (20 preguntas) | ➖ 53,3 frente a 52,9 | ✅ igual: completitud 0,875, respaldo corregido 0,895 frente a 0,900 | **Activar** en C4 |
| **Prefijo de evidencia compartido** | `perf-b/prompt-prefix-cache` con `RESEARCH_SHARED_EVIDENCE_PREFIX=true` | ✅ C5 −16 % mediana, −23 % tiempo LLM (5 preguntas); junto al reranker, −9 % con 20 (prueba 9) | ➖ 60,0 frente a 59,2; 59,3 frente a 58,8 con 20 | ✅ respaldo corregido 0,867 frente a 0,820 (5); 0,825 frente a 0,783 (20); completitud −1 pregunta de 20 | **Activar** en C5 |
| **Reranker por lotes en CPU** | `perf-b/retrieval-gpu` (`RERANK_BATCH_SIZE`) | ✅ C5 −12 % mediana, −9 % recuperación (5 preguntas); −5 % de recuperación con 20 (prueba 9) | ➖ | ✅ igual | **Activar** |
| Arreglos del revisor solos | los tres `EVIDENCE_*=true` | ➖ +9 % con 20 preguntas (ruido) | ➖ | ✅ menos falsos positivos | Activar como requisito del modo de 1 intento, no por velocidad |
| Flash attention | `OLLAMA_FLASH_ATTENTION=1` (servidor) | ➖ 51,6 frente a 51,3 s | ➖ 52,9 | ✅ respuestas idénticas | Nada que hacer: ya activa en 0.33.0 |
| Caché KV q8_0 | `OLLAMA_KV_CACHE_TYPE=q8_0` (servidor) | ❌ +15 % mediana, +29 % p95 | ❌ −21 % (42,0) | ➖ igual | **No usar**; solo si falta VRAM |
| Keep-alive del modelo | `OLLAMA_KEEP_ALIVE=30m` (`.env` de B); `perf/summarizer-keep-alive` en A | ⏳ en B. En A evita ~1 s de recarga tras cada ingesta | ➖ | ➖ | En B ya está bien: el resumidor de `874b552` usa `OLLAMA_KEEP_ALIVE` y no descarga el modelo. Tras 30 min sin uso, la primera pregunta paga la carga |
| Embeddings en la Quadro P2200 | segunda instancia de Ollama (no implementado) | ➖ como mucho −0,2–0,6 % | ➖ | ➖ | **No hacer** |
| `llama-server` (mismo GGUF) | `perf/llm-backend-llamacpp` (no portado a B) | ⏳ en B; ➖ en A (−5 %) | ⏳ en B; ➖ en A | ✅ idénticas en A | No prioritario |
| Decodificación especulativa n-gram | `llama-server` con n-gram | ⏳ en B; ➖ en A | ❌ en A: aceptación del 8,7 % | ➖ | No prioritario |
| Auditoría que conserva toda la evidencia | `RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY=true` (`perf-b/audit-keep-evidence`, prueba 11) | ❌ C5 +15 % mediana: responde en vez de abstenerse, con más pasajes | ➖ 16,2 | ⚠️ 0 abstenciones y completitud 0,625 → 0,725, pero de 3 respuestas rescatadas solo 1 es correcta y 1 es incorrecta | **No activar tal cual**; probar a conservar solo los mejores pasajes |
| Reranker en la T4 por HTTP | `RERANKER_BACKEND=http` (prueba 2) | ⏳ | ➖ (no toca el LLM) | ⏳ mismos rankings si se sirve el mismo modelo | **Siguiente prueba** para C5 |

**En resumen:** para bajar el tiempo sin tocar la calidad, en B se activa el modo de 1 intento con los arreglos del revisor (C4), el prefijo compartido (C5) y el reranker por lotes. Juntos están en `perf-b/combined` y se validaron con 20 preguntas (prueba 9): C4 de 51 a 35 s, C5 de 100 a 92 s. Con el 14B también mejora (C4 de 60 a 52 s, C5 de 182 a 167 s), pero menos, y el 4B sigue siendo más rápido y, en C5, mejor (prueba 10). El servidor se deja como está: flash attention ya activa y la caché KV en f16. Ninguna prueba subió el decode. Para subirlo de verdad haría falta cambiar de modelo o de cuantización de pesos, o pasar a un motor con decodificación especulativa por modelo borrador, y ninguna de esas opciones se ha probado.
