"""Banco de latencia para comparar optimizaciones de inferencia.

No forma parte de las tablas del artículo: reutiliza ``03_run_ablation.py`` sobre
un subconjunto fijo de preguntas (``latency_subset.jsonl``) y compara corridas
con etiquetas nuevas (``A-mac-opt-fa``, ``B-t4-opt-llamacpp``...) contra las
corridas de referencia del artículo (``A-mac``, ``B-t4-4b``), filtradas a las
mismas preguntas y condiciones. Nunca escribe en las carpetas de referencia.

Desde ``backend/``:

    # 1. (una vez) regenerar el subconjunto estratificado por dominio
    python evaluation/paper/06_latency_bench.py subset --size 20

    # 2. medir la rama/configuración actual
    python evaluation/paper/06_latency_bench.py run --label A-mac-opt-fa --user-email tu@correo

    # 3. comparar contra la referencia
    python evaluation/paper/06_latency_bench.py report A-mac A-mac-opt-fa
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import _common

SUBSET_PATH = _common.HERE / "latency_subset.jsonl"
DEFAULT_CONDITIONS = "C4,C5"
DOMAIN_TAGS = ("salud", "ingenieria", "geologia", "historia", "economia", "derecho")
PROTECTED_LABELS = {"A-mac", "B-t4", "B-t4-4b", "B-t4-14b"}


# ── subset ────────────────────────────────────────────────────────────────


def build_subset(size: int, seed: int) -> List[Dict[str, Any]]:
    questions = _common.load_questions(_common.DEFAULT_DATASET)
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for question in questions:
        domain = next((tag for tag in question["tags"] if tag in DOMAIN_TAGS), "otros")
        by_domain[domain].append(question)
    rng = random.Random(seed)
    for bucket in by_domain.values():
        rng.shuffle(bucket)
    # Round-robin across domains so every domain is represented proportionally.
    chosen: List[Dict[str, Any]] = []
    domains = sorted(by_domain)
    while len(chosen) < size and any(by_domain.values()):
        for domain in domains:
            if by_domain[domain] and len(chosen) < size:
                chosen.append(by_domain[domain].pop())
    order = {q["id"]: i for i, q in enumerate(questions)}
    return sorted(chosen, key=lambda q: order[q["id"]])


def cmd_subset(args) -> None:
    subset = build_subset(args.size, args.seed)
    with SUBSET_PATH.open("w", encoding="utf-8") as handle:
        for question in subset:
            handle.write(json.dumps(question, ensure_ascii=False) + "\n")
    print(f"{len(subset)} preguntas -> {SUBSET_PATH}")
    print(", ".join(q["id"] for q in subset))


# ── run ───────────────────────────────────────────────────────────────────


def cmd_run(args) -> None:
    if args.label in PROTECTED_LABELS:
        raise SystemExit(f"{args.label!r} es una etiqueta del artículo; usa una nueva (p. ej. {args.label}-opt-fa).")
    if not SUBSET_PATH.exists():
        raise SystemExit(f"Falta {SUBSET_PATH}; ejecuta primero el subcomando 'subset'.")
    command = [
        sys.executable, str(_common.HERE / "03_run_ablation.py"),
        "--label", args.label,
        "--dataset", str(SUBSET_PATH),
        "--conditions", args.conditions,
        "--repeats", str(args.repeats),
    ]
    if args.user_email:
        command += ["--user-email", args.user_email]
    if args.user_id:
        command += ["--user-id", args.user_id]
    if args.expect_ollama:
        command += ["--expect-ollama", args.expect_ollama]
    print("$", " ".join(command))
    raise SystemExit(subprocess.call(command, cwd=_common.BACKEND_DIR))


# ── report ────────────────────────────────────────────────────────────────


def _percentile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def _sum(values: Iterable[Optional[float]]) -> float:
    return float(sum(v for v in values if isinstance(v, (int, float))))


def summarize(label: str, qids: set, conditions: set) -> Dict[str, Dict[str, Any]]:
    path = _common.results_dir(label) / "runs.jsonl"
    rows = [
        row for row in _common.read_jsonl(path)
        if row.get("qid") in qids and row.get("condition") in conditions and not row.get("error")
    ]
    out: Dict[str, Dict[str, Any]] = {}
    for condition in sorted(conditions):
        runs = [row for row in rows if row["condition"] == condition]
        if not runs:
            continue
        latencies = [row["latency_seconds"] for row in runs]
        calls = [call for row in runs for call in row.get("llm_calls") or []]
        completion = _sum(call.get("completion_tokens") for call in calls)
        prompt = _sum(call.get("prompt_tokens") for call in calls)
        eval_s = _sum(call.get("eval_seconds") for call in calls)
        prompt_s = _sum(call.get("prompt_eval_seconds") for call in calls)
        # OpenAI-compatible backends (LLM_BACKEND=openai) only report wall time per call.
        wall_s = _sum(
            call.get("total_seconds") for call in calls
            if call.get("eval_seconds") is None and call.get("prompt_eval_seconds") is None
        )
        out[condition] = {
            "n": len(runs),
            "median": statistics.median(latencies),
            "p95": _percentile(latencies, 0.95),
            "llm_calls": statistics.mean(len(row.get("llm_calls") or []) for row in runs),
            "single_call": sum(1 for row in runs if len(row.get("llm_calls") or []) == 1) / len(runs),
            "llm_seconds": (eval_s + prompt_s + wall_s) / len(runs),
            "retrieval_seconds": statistics.mean(row.get("retrieval_seconds") or 0 for row in runs),
            "completion_tokens": completion / len(runs),
            "decode_tps": completion / eval_s if eval_s else None,
            "prefill_tps": prompt / prompt_s if prompt_s else None,
            "abstained": sum(1 for row in runs if row.get("abstained")) / len(runs),
        }
    return out


def _fmt(value: Any, digits: int = 1, pct: bool = False) -> str:
    if value is None:
        return "—"
    if pct:
        return f"{value * 100:.0f} %"
    return f"{value:.{digits}f}"


def cmd_report(args) -> None:
    subset = _common.load_questions(Path(args.dataset))
    qids = {q["id"] for q in subset}
    conditions = {c.strip().upper() for c in args.conditions.split(",") if c.strip()}
    summaries = {label: summarize(label, qids, conditions) for label in args.labels}
    baseline = args.labels[0]
    metrics = [
        ("n", "ejecuciones", 0, False),
        ("median", "latencia mediana (s)", 1, False),
        ("p95", "latencia p95 (s)", 1, False),
        ("llm_calls", "llamadas LLM / ejecución", 2, False),
        ("single_call", "resueltas en 1 llamada", 0, True),
        ("llm_seconds", "tiempo LLM / ejecución (s)", 1, False),
        ("retrieval_seconds", "recuperación / ejecución (s)", 1, False),
        ("completion_tokens", "tokens generados / ejecución", 0, False),
        ("decode_tps", "decode (tok/s)", 1, False),
        ("prefill_tps", "prefill (tok/s)", 0, False),
        ("abstained", "abstenciones", 0, True),
    ]
    lines = [f"Subconjunto: {len(qids)} preguntas ({Path(args.dataset).name}); referencia = {baseline}", ""]
    for condition in sorted(conditions):
        present = [label for label in args.labels if condition in summaries[label]]
        if not present:
            continue
        lines.append(f"### {condition}")
        lines.append("")
        lines.append("| Métrica | " + " | ".join(present) + " |")
        lines.append("|---|" + "---|" * len(present))
        for key, title, digits, pct in metrics:
            cells = []
            base = summaries[baseline].get(condition, {}).get(key)
            for label in present:
                value = summaries[label][condition].get(key)
                cell = _fmt(value, digits, pct)
                if label != baseline and key in {"median", "p95", "llm_seconds"} and base and value is not None:
                    cell += f" ({(value / base - 1) * 100:+.0f} %)"
                cells.append(cell)
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
        lines.append("")
    report = "\n".join(lines)
    print(report)
    if args.output:
        Path(args.output).write_text(report + "\n", encoding="utf-8")
        print(f"Guardado en {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_subset = sub.add_parser("subset", help="Regenera latency_subset.jsonl (estratificado por dominio).")
    p_subset.add_argument("--size", type=int, default=20)
    p_subset.add_argument("--seed", type=int, default=13)
    p_subset.set_defaults(func=cmd_subset)

    p_run = sub.add_parser("run", help="Ejecuta 03_run_ablation.py sobre el subconjunto.")
    p_run.add_argument("--label", required=True)
    _common.add_user_args(p_run)
    p_run.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    p_run.add_argument("--repeats", type=int, default=1)
    p_run.add_argument("--expect-ollama")
    p_run.set_defaults(func=cmd_run)

    p_report = sub.add_parser("report", help="Compara etiquetas; la primera es la referencia.")
    p_report.add_argument("labels", nargs="+")
    p_report.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    p_report.add_argument("--dataset", default=str(SUBSET_PATH))
    p_report.add_argument("--output", help="Escribe el informe Markdown en este archivo.")
    p_report.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
