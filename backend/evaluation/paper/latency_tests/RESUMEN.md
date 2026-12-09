# Resumen de las pruebas de latencia y calidad de ATLAS

Síntesis de todas las pruebas de latencia (pruebas 1 a 11), de lo que se concluye de ellas y de los cambios al agente que se derivan. Escrito el 2026-12-09. El detalle de cada prueba, con sus tablas completas, está en [`RESULTADOS.md`](RESULTADOS.md); los datos brutos, en `evidencia_b/` y `evidencia_mac/`.

## 1. Contexto

| | Configuración A | Configuración B (principal) |
|---|---|---|
| Hardware | Mac M1 8 GB | Cliente Zorin (i7-2600, sin GPU) + servidor Windows con Tesla T4 |
| Motor | Ollama 0.40.18 | Ollama 0.33.0 (fijada: con 0.34.4 C5 se abstiene) |
| Modelos | 4B | `qwen3:4b-instruct-2507-q4_K_M` (y `qwen3:14b-q4_K_M` en las pruebas 10 y 11) |
| Ramas | `perf/*` | `perf-b/*` sobre `874b552` |

- **Condiciones medidas:** C4 (`simple_rag`, 1–2 llamadas al LLM) y C5 (`research_rag`, unas 7 llamadas).
- **Diseño:** pareado (las mismas preguntas en base y variante), un factor a la vez, cribado con 5 preguntas, validación con 20 y una base medida el mismo día. Ver [Diseño del experimento](RESULTADOS.md#diseño-del-experimento).
- **Calidad:** completitud (cita el pasaje clave), respaldo de afirmaciones con dos criterios (el del artículo y el corregido, contra el pasaje padre) y abstenciones.
- **Límites:** una sola repetición, orden sin aleatorizar, sin prueba estadística. Con 20 preguntas, una sola pregunta mueve la completitud 0,05.

## 2. Dónde se va el tiempo (4B, base)

| C4, mediana 51 s | Tiempo | % |
|---|---|---|
| Decode (1515 tokens a 53 tok/s) | 28,6 s | ~56 % |
| Recuperación (búsqueda + reranker en CPU) | 14,2 s | ~28 % |
| Prefill | 3,1 s | ~6 % |
| Resto | ~5 s | ~10 % |

- **En C5 manda la recuperación:** de 40 a 85 s por pregunta, entre la mitad y dos tercios del total.
- **El decode está lejos del techo:** unos 53–60 tok/s frente a ~125 tok/s teóricos (320 GB/s de ancho de banda de la T4 entre ~2,5 GB de pesos).

## 3. Resultados de cada prueba (configuración B)

| # | Cambio | Condición | Latencia | Decode | Calidad | Veredicto |
|---|---|---|---|---|---|---|
| 1/3 | Reranker por lotes en CPU | C5, 5 preg. | −12 % (recuperación −9 %) | ➖ | igual | ✅ |
| 6 | Prefijo de evidencia compartido | C5, 5 preg. | −16 % (LLM −23 %) | ➖ | igual | ✅ |
| 4 | Arreglos del revisor de citas | C4, 20 preg. | +9 % (ruido) | ➖ | menos falsos positivos | requisito de la 5 |
| 5 | Arreglos + 1 intento | C4, 20 preg. | **51,3 → 36,2 s (−29 %)**; p95 −35 % | ➖ | completitud 0,875 igual; respaldo 0,900 → 0,895 | ✅ |
| 7 | Flash attention forzada | C4, 20 preg. | 51,6 s (igual) | 52,9 (igual) | respuestas idénticas | ➖ ya venía activa |
| 7 | Caché KV en q8_0 | C4, 20 preg. | +15 % mediana, +29 % p95 | **−21 % (42,0)** | igual | ❌ |
| — | Embeddings en la Quadro | C4/C5 | 0,2–0,6 % del total | ➖ | — | ❌ no vale la pena |
| 9 | Todo junto (`perf-b/combined`), 4B | C4 y C5, 20 preg. | **C4 −31 %, C5 −9 %** | ➖ | respaldo igual o mejor | ✅ **usar** |
| 10 | Todo junto, 14B | C4 y C5, 20 preg. | C4 −13 %, C5 −8 % | ➖ | respaldo igual | ✅ rinde menos |
| 11 | Auditoría que conserva toda la evidencia, 14B | C5, 20 preg. | +15 % | ➖ | 0 abstenciones, pero solo 1 de 3 rescates correcto | ⚠️ no activar así |
| 11b | Auditoría que conserva los 3 pasajes más centrales | C5 | — | — | — | preparada, sin correr |

**Configuración A (Mac, 5 preguntas):**

| Cambio | Resultado |
|---|---|
| Caché KV q8_0 | decode −19 % (15,5 → 12,5 tok/s) |
| 1 intento | −55 % (146 → 65 s); 4 de 5 respuestas correctas |
| Prefijo compartido | −15 % (98 → 84 s) |
| `llama-server` | 139 frente a 146 s, sin ganancia real |
| Decodificación especulativa n-gram | solo acepta el 8,7 % de los tokens |

**La prueba combinada en detalle** (pruebas 9 y 10, cada modelo contra su base del mismo día):

| | 4B base | 4B combinada | 14B base | 14B combinada |
|---|---|---|---|---|
| C4: mediana | 50,9 s | **35,0 s** | 60,0 s | 51,9 s |
| C4: p95 | 80,1 s | 48,0 s | 95,0 s | 60,4 s |
| C4: completitud / respaldo | 0,775 / 0,900 | 0,825 / 0,895 | 0,775 / 1,000 | 0,825 / 1,000 |
| C5: mediana | 100,2 s | **91,5 s** | 182,3 s | 167,4 s |
| C5: completitud / respaldo | 0,750 / 0,783 | 0,700 / 0,825 | 0,550 / 0,651 | 0,625 / 0,690 |
| Decode (C4 / C5) | 53 / 59 | 54 / 59 | 16 / 16,5 | 16 / 16 |

## 4. El 4B frente al 14B

| | 4B | 14B |
|---|---|---|
| Memoria en GPU | 3694 MiB | 9983 MiB |
| Decode | 53–59 tok/s | 16 tok/s (3,3 veces más lento) |
| C4, combinada | **35 s**, respaldo 0,895, 2 abstenciones | 52 s, **respaldo 1,000, 0 abstenciones** |
| C5, combinada | **92 s, completitud 0,70, 0 abstenciones** | 167 s, completitud 0,625, 4 abstenciones |
| C4, 50 preguntas del artículo (completitud / respaldo) | **0,847** / 0,920 | 0,767 / **0,990** |
| C5, 50 preguntas del artículo (completitud / abstenciones) | **0,757 / 2** | 0,690 / 6 |

- El 4B es la mejor opción general. El 14B solo compensa en C4, si importa más el respaldo que el tiempo.
- Las latencias del 4B en el artículo no son válidas: el modelo quedó cargado al 94 % en GPU, el decode cayó a 24 tok/s y C4 tardó 122 s, frente a 51 s con el modelo al 100 %.

## 5. Por qué el 14B pierde en C5

| Hipótesis | Resultado |
|---|---|
| El plan de búsqueda se corta en 256 tokens y se pierde | ❌ **Descartada.** El 14B se corta en el 66 % de las preguntas (el 4B, en el 28 %), pero LangChain repara el JSON: ATLAS lee los 50 de 50 planes del 14B y 48 de 50 del 4B. |
| El 14B divide las preguntas en demasiadas facetas | ➖ **Efecto menor.** Usa 4,6 facetas de media frente a 3,2; sobre las mismas preguntas le cuesta unos 0,05 de completitud. El número de facetas indica sobre todo lo difícil que es la pregunta. |
| La auditoría vacía la evidencia | ✅ **Causa principal.** Cuando la auditoría no cubre ninguna faceta, el 14B tampoco marca ningún pasaje, ATLAS se queda sin evidencia y se abstiene. Explica 5 de sus 6 abstenciones con 50 preguntas; el 4B, en la misma situación, conserva evidencia en 11 de 13 casos. |

**Prueba 11, conservar toda la evidencia** (14B, C5, 20 preguntas):

| | Base | Conserva todo |
|---|---|---|
| Abstenciones | 3 | **0** |
| Completitud | 0,625 | 0,725 |
| Respaldo corregido | 0,784 | 0,909 |
| Mediana | 197,5 s | 226,6 s (+15 %) |

- **Solo cambian 5 de las 20 preguntas;** las demás son idénticas token a token.
- **Revisión manual de las 3 respuestas rescatadas:**
  - **q006, correcta.**
  - **q026, una abstención con otras palabras,** aunque la métrica la cuenta como completa.
  - **q020, incorrecta:** confundida por 10 pasajes de 6 documentos, varios ajenos a la pregunta.
- **Las métricas exageran la mejora:** el respaldo sube en parte porque las abstenciones puntúan 0.

## 6. Conclusiones

1. **Lo que más baja la latencia es generar menos tokens, no generarlos más rápido.** Las mejoras vinieron de evitar llamadas (1 intento) y de reutilizar contexto (prefijo compartido).
2. **Ninguna prueba subió el decode.** La única que lo cambió, la caché KV en q8_0, lo bajó un 21 %. Flash attention ya viene activa en Ollama 0.33.0.
3. **Los cambios se suman sin estorbarse:** juntos, C4 −31 % y C5 −9 % con el 4B, sin perder calidad.
4. **El siguiente cuello de botella es la recuperación,** sobre todo en C5 (67–85 s por pregunta) y dentro de ella el reranker en CPU.
5. **El 4B es mejor opción que el 14B** en esta tarea: más rápido y mejor en C5.
6. **La desventaja del 14B en C5 viene de cómo ATLAS usa su auditoría,** no de que entienda peor. Conservar toda la evidencia lo arregla en las métricas, pero mete ruido que lleva a respuestas incorrectas.
7. **Las métricas automáticas tienen puntos ciegos:**
   - El criterio de respaldo del artículo castiga respuestas correctas, porque compara contra el fragmento hijo y no contra el pasaje que vio el modelo.
   - La completitud cuenta como completa una respuesta que dice "no se encontró" pero cita el documento clave.
8. **Solo se puede comparar contra una base del mismo día:** entre sesiones, la latencia absoluta llegó a cambiar más del doble con el mismo código.

## 7. Cambios al agente que se derivan

**Listos para adoptar (medidos y validados):**

| Cambio | Cómo | Efecto medido |
|---|---|---|
| Un solo intento en C4, con los arreglos del revisor | `DIRECT_RAG_MAX_ATTEMPTS=1` + `EVIDENCE_NUMBER_NORMALIZATION`, `EVIDENCE_CHECK_PARENT_TEXT` y `EVIDENCE_ROBUST_SENTENCE_SPLIT=true` | C4 −29 a −31 %, misma calidad |
| Prefijo de evidencia compartido en C5 | `RESEARCH_SHARED_EVIDENCE_PREFIX=true` | tiempo LLM −12 a −23 % |
| Reranker por lotes | `RERANK_BATCH_SIZE=32` (`perf-b/retrieval-gpu`) | recuperación −5 a −9 % |
| Generador por defecto: el 4B | `qwen3:4b-instruct-2507-q4_K_M` | el más rápido y el mejor en C5 |

Los tres primeros ya están juntos en `perf-b/combined`. Activarlos por defecto en la configuración B, o fusionar esa rama, es el paso natural.

**En el servidor:**
- Dejar la caché KV en f16 (no definir `OLLAMA_KV_CACHE_TYPE`) y no tocar flash attention.
- Mantener Ollama 0.33.0.
- Comprobar que el modelo quede al 100 % en GPU antes de evaluar; al 94 % el decode se reduce a la mitad.

**Por probar, de más a menos prometedor:**
1. **Auditoría con los N pasajes más centrales (prueba 11b, preparada):** si la auditoría no marca ninguno, conservar 3 en vez de ninguno o todos. Objetivo: rescatar casos como q006 sin el ruido que confundió a q020.
2. **Reranker en la T4 por HTTP (prueba 2):** ataca la recuperación de C5, el mayor cuello de botella que queda. Requiere servir el mismo cross-encoder en el servidor (TEI o Infinity).
3. **Mejorar el prompt de la auditoría:** pedir explícitamente que nombre pasajes parcialmente útiles aunque no cubran ninguna faceta, o tratar una auditoría vacía como señal para otra ronda de búsqueda en vez de abstenerse.
4. **Limitar las facetas del plan,** por ejemplo a 3–4 en lugar de 5. El efecto medido es pequeño, pero reduciría búsquedas y tokens en C5.
5. **Probar `qwen3:30b-a3b-instruct-2507`:** de la misma versión que el 4B, con solo 3,3B parámetros activos por token. No cabe solo en la T4 en Q4 (~18–19 GB), así que habría que repartirlo con la Quadro o usar Q3.

**No hacer:**
- Caché KV en q8_0: baja el decode un 21 %.
- Mover los embeddings a la Quadro: pesan menos del 1 %.
- Subir `RETRIEVAL_PLANNER_MAX_TOKENS`: el plan ya se lee bien, y con el 14B haría falta subir también el tiempo máximo de 30 s.
- Activar `RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY` tal cual: rescata abstenciones a cambio de respuestas incorrectas.

**En la evaluación:**
- Usar el criterio de respaldo corregido (contra el pasaje padre).
- Detectar como abstención las respuestas que dicen que la evidencia no menciona el dato, aunque citen el documento clave.
- Para conclusiones firmes: 3 repeticiones o más, intercalar base y variante, y aplicar una prueba pareada (Wilcoxon o *bootstrap*).
