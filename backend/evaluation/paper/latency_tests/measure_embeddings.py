"""Mide cuánto pesan los embeddings en la latencia de la configuración B.

A) Llamadas sueltas: embed_query de ATLAS (el mismo cliente Ollama y el mismo
   prefijo de instrucción que usa la recuperación) sobre las preguntas del
   subconjunto, junto con el RTT de red como referencia.
B) Dentro del pipeline: ejecuta C4 y C5 con el código real y cronometra cada
   embed_query que hace la recuperación, para saber qué fracción de la latencia
   total y de la recuperación son embeddings.

No escribe en results/. Desde backend/ del checkout principal:
    LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M ../.venv/bin/python ~/atlas-latency/measure_embeddings.py \
        --dataset ~/atlas-latency/subset20.jsonl --pipeline-questions q005,q014,q031
"""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import time
import urllib.request
from pathlib import Path

PAPER = Path.cwd() / "evaluation" / "paper"
sys.path.insert(0, str(PAPER))
import _common  # noqa: E402

_common.bootstrap()


def pct(values, q):
    return _common.percentile(values, q)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--user-email", default="atlas-eval-b@eval.test")
    parser.add_argument("--pipeline-questions", default="q005,q014,q031",
                        help="Preguntas para la parte B (vacío para omitirla).")
    parser.add_argument("--conditions", default="C4,C5")
    args = parser.parse_args()

    from app.config import get_settings
    from app.rag import embeddings, retriever

    settings = get_settings()
    questions = _common.load_questions(args.dataset)
    print(f"LLM {settings.LLM_MODEL} | embeddings {settings.EMBEDDING_OLLAMA_MODEL} en {settings.OLLAMA_BASE_URL}")

    # ── A) llamadas sueltas ──────────────────────────────────────────
    rtt = []
    for _ in range(20):
        start = time.perf_counter()
        urllib.request.urlopen(settings.OLLAMA_BASE_URL + "/api/version", timeout=5).read()
        rtt.append((time.perf_counter() - start) * 1000)
    embeddings.embed_query("calentamiento")  # carga el modelo si no está residente
    single = []
    for question in questions:
        start = time.perf_counter()
        vector = embeddings.embed_query(question["question"])
        single.append((time.perf_counter() - start) * 1000)
    print(f"\nA) {len(single)} embed_query sueltos ({len(vector)} dim.)")
    print(f"   embed_query: mediana {pct(single, 50):.1f} ms, p95 {pct(single, 95):.1f} ms, máx {max(single):.1f} ms")
    print(f"   RTT de red (/api/version): mediana {pct(rtt, 50):.1f} ms, p95 {pct(rtt, 95):.1f} ms")

    wanted = [q.strip() for q in args.pipeline_questions.split(",") if q.strip()]
    if not wanted:
        return

    # ── B) dentro del pipeline ───────────────────────────────────────
    calls: list[float] = []
    original = retriever.embed_query

    def timed_embed(query):
        start = time.perf_counter()
        try:
            return original(query)
        finally:
            calls.append(time.perf_counter() - start)

    retriever.embed_query = timed_embed
    spec = importlib.util.spec_from_file_location("ablation", PAPER / "03_run_ablation.py")
    ablation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ablation)
    import _instrument

    _instrument.install()
    user_id = _common.resolve_user_id(args.user_email, None)
    by_id = {q["id"]: q for q in questions}
    conditions = [c.strip().upper() for c in args.conditions.split(",") if c.strip()]
    print(f"\nB) pipeline real: {', '.join(wanted)} × {', '.join(conditions)}")
    print("   | Pregunta | Cond. | Latencia (s) | Recuperación (s) | embed_query | Embeddings (s) | % latencia | % recuperación |")
    print("   |---|---|---|---|---|---|---|---|")
    totals = {c: [0.0, 0.0, 0.0, 0] for c in conditions}
    for qid in wanted:
        for condition in conditions:
            calls.clear()
            record = ablation.run_one(condition, by_id[qid], 0, user_id, "medicion-embeddings")
            emb = sum(calls)
            lat, ret = record["latency_seconds"], record["retrieval_seconds"]
            t = totals[condition]
            t[0] += lat; t[1] += ret; t[2] += emb; t[3] += len(calls)
            status = f" ERROR {record['error']}" if record["error"] else ""
            print(f"   | {qid} | {condition} | {lat:.1f} | {ret:.1f} | {len(calls)} | {emb:.2f} | "
                  f"{100 * emb / lat:.1f} % | {100 * emb / ret if ret else 0:.1f} % |{status}")
    for condition, (lat, ret, emb, n) in totals.items():
        print(f"   Total {condition}: {n} embed_query, {emb:.2f} s de {lat:.1f} s "
              f"({100 * emb / lat:.1f} % de la latencia, {100 * emb / ret if ret else 0:.1f} % de la recuperación)")


if __name__ == "__main__":
    main()
