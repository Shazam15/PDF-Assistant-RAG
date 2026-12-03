Subconjunto: 5 preguntas (subset5.jsonl); referencia = A-mac-kvtest-f16

### C4

| Métrica | A-mac-kvtest-f16 | A-mac-kvtest-q8 | A-mac-fdc-norm | A-mac-fdc-1call | A-mac-fdc-fix | A-mac-fdc-fix-1call | A-mac-llama-base | A-mac-llama-ngram |
|---|---|---|---|---|---|---|---|---|
| ejecuciones | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| latencia mediana (s) | 146.3 | 166.8 (+14 %) | 132.5 (-9 %) | 90.7 (-38 %) | 137.7 (-6 %) | 65.2 (-55 %) | 138.8 (-5 %) | 123.5 (-16 %) |
| latencia p95 (s) | 192.9 | 247.4 (+28 %) | 192.6 (-0 %) | 123.9 (-36 %) | 199.3 (+3 %) | 101.5 (-47 %) | 185.0 (-4 %) | 187.4 (-3 %) |
| llamadas LLM / ejecución | 2.00 | 2.00 | 2.00 | 1.00 | 1.80 | 1.00 | 2.00 | 2.00 |
| resueltas en 1 llamada | 0 % | 0 % | 0 % | 100 % | 20 % | 100 % | 0 % | 0 % |
| tiempo LLM / ejecución (s) | 108.7 | 133.2 (+23 %) | 109.9 (+1 %) | 66.2 (-39 %) | 111.8 (+3 %) | 46.9 (-57 %) | 107.5 (-1 %) | 104.7 (-4 %) |
| recuperación / ejecución (s) | 10.8 | 8.6 | 8.6 | 10.4 | 10.6 | 9.1 | 11.1 | 8.5 |
| tokens generados / ejecución | 1265 | 1307 | 1293 | 722 | 1346 | 723 | 1265 | 1227 |
| decode (tok/s) | 15.5 | 12.5 | 15.5 | 15.6 | 15.7 | 16.0 | — | — |
| prefill (tok/s) | 416 | 394 | 421 | 277 | 387 | 3208 | — | — |
| abstenciones | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % |

