# Rendimiento de Ollama: flash attention y KV cache cuantizado

Estos ajustes son del **servidor** de Ollama: variables de entorno, no `.env` del
backend. Afectan a todos los modelos que sirva ese Ollama.

| Variable | Valor recomendado | Qué hace |
|---|---|---|
| `OLLAMA_FLASH_ATTENTION` | `1` | Atención exacta por bloques. Igual calidad, algo más rápida al leer prompts largos y con menos memoria. Hace falta para cuantizar el KV cache. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` en la T4; **no en el Mac** (ver abajo) | Guarda el KV cache en 8 bits: la mitad de memoria, sin pérdida apreciable. **No uses `q4_0`**: degrada la recuperación de detalles en contexto largo, que es lo que necesitan las citas textuales. |

## Qué esperar

Para `qwen3:4b-instruct-2507-q4_K_M` a 8.192 tokens de contexto, el KV cache ocupa
1.152 MiB en f16 (medido en el log del Mac) y 576 MiB en q8_0.

- **Mac M1 8 GB:**
  - En las corridas del artículo, Ollama ya activaba flash attention sola (`flash_attn = auto` → `Flash Attention enabled` en `~/.ollama/logs/server-*.log`). Fijarla a `1` solo garantiza que siga así.
  - **No uses `q8_0`.** Medido el 2026-12-02, con Ollama 0.40.18 y 5 preguntas en C4: el KV cache baja de 1.152 a 612 MiB, pero el decode cae de 15,5 a 12,5 tok/s y la latencia mediana sube de 146 a 167 s (+14 %). En Metal, descuantizar dentro de flash attention cuesta más de lo que ahorra con unos 5.500 tokens de contexto. Evidencia: `backend/evaluation/paper/latency_tests/` en `perf/latency-bench` (`A-mac-kvtest-f16` frente a `A-mac-kvtest-q8`).
  - Solo tendría sentido si el problema fuera quedarse sin memoria, no la velocidad.
- **Tesla T4 (16 GB):**
  - Con 4B sobra VRAM, así que `q8_0` casi no cambia nada. Sirve si subes a 14B o a más contexto.
  - Flash attention ahorra poco: el prefill ya va a ~4–5k tok/s.
  - Verifica en el log si ya estaba activa (`00_server_info.ps1` ahora lo registra).

Mide antes y después con `backend/evaluation/paper/06_latency_bench.py` (rama
`perf/latency-bench`), con una etiqueta nueva por cambio.

## Cómo configurarlo

**macOS (app de Ollama).** La app lee `launchctl`, no tu shell:

```bash
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
```

Cierra Ollama desde la barra de menús y vuelve a abrirlo. `launchctl setenv` no
sobrevive a un reinicio; repítelo, o arranca con `ollama serve` desde una shell
que exporte las variables.

**Windows.** Ve a *Editar las variables de entorno de esta cuenta*, añade las dos
variables y luego cierra Ollama desde la bandeja y vuelve a abrirlo.

**Linux (systemd).** Ejecuta `sudo systemctl edit ollama` y añade:

```ini
[Service]
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
```

Después ejecuta `sudo systemctl restart ollama`.

## Cómo verificar que se aplicó

Ollama puede volver a f16 sin avisar si el modelo o el backend no soportan el
tipo pedido. Comprueba lo **aplicado**, no lo configurado:

1. Haz una consulta para que cargue el modelo.
2. Busca en el log del servidor:
   - `Flash Attention enabled` (o `flash_attn = 1`).
   - `llama_kv_cache: size = ... K (q8_0) ... V (q8_0)`. Si dice `K (f16)`, no se aplicó.
3. `ollama ps` debe mostrar **`100% GPU`**. Si muestra un reparto CPU/GPU, hay capas fuera de la GPU y la latencia empeora mucho.

`00_environment.py` (Ollama local) y `00_server_info.ps1` (servidor Windows)
registran estas líneas del log en la Tabla 2 del entorno.

Rutas del log:
- **macOS:** `~/.ollama/logs/server.log` (y `server-N.log`).
- **Windows:** `%LOCALAPPDATA%\Ollama\server.log`.
- **Linux:** `journalctl -u ollama`.

## Reproducibilidad del artículo

Las corridas `A-mac`, `B-t4-4b` y `B-t4-14b` se hicieron con KV en f16.
- Para **reproducirlas**, no definas `OLLAMA_KV_CACHE_TYPE`.
- Para **medir optimizaciones**, usa siempre etiquetas nuevas (`A-mac-opt-kvq8`, `B-t4-opt-fa`...).
