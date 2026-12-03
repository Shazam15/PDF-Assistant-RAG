"""Compara calidad y latencia de corridas C4 sobre el mismo subconjunto.

Usa las métricas por ejecución de 05_make_tables.py (precisión de citas,
respaldo de afirmaciones con el criterio del sistema, completitud frente al
gold) sin ejecutar ese script, que reescribiría results/tables/ del artículo.
Evalúa todas las etiquetas con el código del checkout principal, para que el
criterio sea el mismo aunque las corridas vengan de ramas distintas.

    cd <repo>/backend
    ../.venv/bin/python ~/atlas-latency/quality_compare.py B-t4-lt20-base B-t4-lt20-fdc-fix B-t4-lt20-fdc-fix-1call \
        --dataset ~/atlas-latency/subset20.jsonl --condition C4

Con --parent, el respaldo se mide contra el pasaje padre; ejecutado desde un
worktree de perf-b/first-draft-citations con EVIDENCE_NUMBER_NORMALIZATION=true
y EVIDENCE_ROBUST_SENTENCE_SPLIT=true usa además el criterio corregido.
"""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

BACKEND = Path.cwd()
PAPER = BACKEND / "evaluation" / "paper"
sys.path.insert(0, str(PAPER))
import _common  # noqa: E402

_common.bootstrap()
spec = importlib.util.spec_from_file_location("make_tables", PAPER / "05_make_tables.py")
make_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_tables)


def parent_support(run):
    """Claim support checked against the parent passage the model wrote from.

    runs.jsonl keeps the child text in ``evidence`` and, in the same order, the
    passage handed to the generator in ``contexts`` (graph context appended last).
    Number reading and sentence splitting follow whatever the running checkout's
    agent does, so run this from the perf-b/first-draft-citations code with its
    EVIDENCE_* switches on to use the corrected criterion.
    """
    agent = make_tables.ClaimChecker(nli=False).agent
    evidence, contexts = run.get("evidence") or [], run.get("contexts") or []
    texts = {e["source_id"]: (contexts[i] if i < len(contexts) else e.get("text") or "")
             for i, e in enumerate(evidence) if e.get("source_id")}
    claims = [s for s in agent._answer_sentences(run.get("answer") or "") if agent._is_substantive_claim(s)]
    if not claims:
        return None
    supported = 0
    for claim in claims:
        ids = set(make_tables.CIT.findall(claim))
        if ids and ids <= set(texts):
            premise = "\n".join(texts[i] for i in sorted(ids))
            supported += agent._claim_support_issue(claim, premise, verify_entailment=False) is None
    return supported / len(claims)


def mean(values):
    clean = [v for v in values if v is not None]
    return statistics.mean(clean) if clean else None


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", nargs="+", help="La primera es la referencia.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--condition", default="C4")
    parser.add_argument("--parent", action="store_true",
                        help="Respaldo contra el pasaje padre (contexts) en lugar del fragmento hijo.")
    args = parser.parse_args()

    questions = {q["id"]: q for q in _common.load_questions(args.dataset)}
    checker = make_tables.ClaimChecker(nli=False)
    per_label = {}
    for label in args.labels:
        rows = [r for r in _common.read_jsonl(_common.RESULTS_DIR / label / "runs.jsonl")
                if r["condition"] == args.condition and r["qid"] in questions and not r.get("error")]
        per_label[label] = {}
        for r in rows:
            metrics = make_tables.run_metrics(r, questions[r["qid"]]["gold"], "page", checker)
            if args.parent:
                metrics["claim_support"] = parent_support(r)
            per_label[label][r["qid"]] = {**metrics, "answer": r["answer"]}
    criterion = ("pasaje padre que vio el modelo" if args.parent else "fragmento hijo (criterio del artículo)")
    print(f"Respaldo de afirmaciones contra: {criterion}")

    common = sorted(set.intersection(*(set(m) for m in per_label.values())))
    print(f"Preguntas evaluadas en todas las etiquetas: {len(common)} de {len(questions)}\n")
    metrics = [
        ("latency_seconds", "latencia mediana (s)", "median", 1),
        ("llm_calls", "llamadas LLM (media)", "mean", 2),
        ("citation_precision", "precisión de citas", "mean", 3),
        ("claim_support", "respaldo de afirmaciones", "mean", 3),
        ("completeness", "completitud (gold citado)", "mean", 3),
        ("citation_grounded", "citas que caen en el gold", "mean", 3),
        ("abstained", "abstenciones", "sum", 0),
        ("v_prune_synthesis", "respuestas podadas", "sum", 0),
    ]
    print("| Métrica | " + " | ".join(args.labels) + " |")
    print("|---|" + "---|" * len(args.labels))
    for key, title, agg, digits in metrics:
        cells = []
        for label in args.labels:
            values = [per_label[label][q].get(key) for q in common]
            if agg == "median":
                value = statistics.median(v for v in values if v is not None)
            elif agg == "sum":
                value = sum(1 for v in values if v)
            else:
                value = mean([float(v) if v is not None else None for v in values])
            cells.append(fmt(value, digits) if agg != "sum" else str(value))
        print(f"| {title} | " + " | ".join(cells) + " |")

    # Token rates: ratio of totals over all runs (Ollama's eval_count/eval_duration),
    # so long answers weigh more than short ones, as in 06_latency_bench.py.
    def rate(label, tokens_key, seconds_key):
        tokens = sum(per_label[label][q].get(tokens_key) or 0 for q in common)
        seconds = sum(per_label[label][q].get(seconds_key) or 0 for q in common)
        return tokens / seconds if seconds else None

    rates = [
        ("tokens generados / ejecución", lambda l: mean([per_label[l][q].get("completion_tokens") for q in common]), 0),
        ("tokens de prompt / ejecución", lambda l: mean([per_label[l][q].get("prompt_tokens") for q in common]), 0),
        ("tiempo LLM / ejecución (s)", lambda l: mean([(per_label[l][q].get("eval_seconds") or 0)
                                                     + (per_label[l][q].get("prompt_eval_seconds") or 0) for q in common]), 1),
        ("decode (tokens/s)", lambda l: rate(l, "completion_tokens", "eval_seconds"), 1),
        ("prefill (tokens/s)*", lambda l: rate(l, "prompt_tokens", "prompt_eval_seconds"), 0),
        ("tokens generados / s de latencia total", lambda l: rate(l, "completion_tokens", "latency_seconds"), 1),
    ]
    for title, fn, digits in rates:
        print(f"| {title} | " + " | ".join(fmt(fn(label), digits) for label in args.labels) + " |")
    print("\n* El prefill de Ollama cuenta los tokens del prompt aunque reutilice su caché de prefijos, así que "
          "una cifra muy alta indica caché, no velocidad real.")

    base = args.labels[0]
    def decode(m):
        return (m.get("completion_tokens") or 0) / m["eval_seconds"] if m.get("eval_seconds") else None

    print("\nPor pregunta (completitud / respaldo / latencia / tokens generados @ decode tok/s):")
    for q in common:
        parts = [f"{label.split('-')[-1] if label != base else 'base'}: "
                 f"{fmt(per_label[label][q].get('completeness'), 2)} / {fmt(per_label[label][q].get('claim_support'), 2)} / "
                 f"{per_label[label][q]['latency_seconds']:.0f}s / "
                 f"{per_label[label][q].get('completion_tokens') or 0} @ {fmt(decode(per_label[label][q]), 0)}"
                 for label in args.labels]
        worse = [label for label in args.labels[1:]
                 if (per_label[label][q].get("completeness") or 0) < (per_label[base][q].get("completeness") or 0)]
        print(f"  {q}: " + " | ".join(parts) + (f"   <- menos completitud: {', '.join(worse)}" if worse else ""))


if __name__ == "__main__":
    main()
