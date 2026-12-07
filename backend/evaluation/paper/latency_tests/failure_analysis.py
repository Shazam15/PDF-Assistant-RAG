"""Por qué un modelo responde mejor que otro: desglose por pregunta y tipo de fallo.

Lee los runs.jsonl de dos etiquetas (por ejemplo el 4B y el 14B con la misma rama) y,
para cada pregunta, compara la traza: si la planificación se cortó por longitud, cuántas
rondas hizo, qué evidencia llegó a la respuesta, si se podó y si terminó en abstención.
Clasifica cada fallo de completitud en un tipo y resume cuántos hay por modelo.

    cd <repo>/backend
    ../.venv/bin/python ~/atlas-latency/failure_analysis.py B-t4-cmb B-t4-14b-cmb \
        --dataset ~/atlas-latency/subset20.jsonl --condition C5 [--replay-plan] [--output informe.md]

Con --replay-plan repite solo la llamada de planificación (understand) de C5 con cada
modelo, igual que build_research_plan (JSON mode, temperatura 0, mismo prompt y el mismo
límite de tokens), la lee con el mismo parser que ATLAS (PydanticOutputParser de LangChain,
que repara JSON cortado) y cuenta las facetas que se usarían. Solo si ni así se puede leer,
ATLAS cae al plan de reserva: una sola faceta con la pregunta literal. No escribe nada en
results/.

Tipos de fallo (por ejecución con completitud < 1):
  abstención: la auditoría descartó toda la evidencia
                            la auditoría no marcó ningún pasaje como relevante, la evidencia quedó
                            vacía y no hubo redacción (research_agent.audit_node filtra por
                            relevant_indices; _audit_research_coverage devuelve [] si no cubre nada)
  abstención sin evidencia  terminó sin pasajes entregados por otra causa
  abstención por poda       había evidencia, pero el revisor podó la respuesta hasta abstenerse
  gold no entregado         la respuesta no recibió el pasaje clave (recuperación o selección)
  gold entregado, no citado el pasaje clave estaba en la evidencia, pero la respuesta no lo cita
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

BACKEND = Path.cwd()
PAPER = BACKEND / "evaluation" / "paper"
sys.path.insert(0, str(PAPER))
import _common  # noqa: E402

CATEGORIES = ("ok", "parcial", "abstención: la auditoría descartó toda la evidencia", "abstención sin evidencia", "abstención por poda",
              "gold no entregado", "gold entregado, no citado")


def cited_chunks(run):
    import re
    source_ids = {s.get("source_id") for s in run.get("sources") or [] if s.get("source_id")}
    by_id = {e["source_id"]: e for e in run.get("evidence") or [] if e.get("source_id")}
    cited = set(re.findall(r"\[((?:D|W)\d+)\]", run.get("answer") or ""))
    return [by_id[c] for c in cited if c in source_ids and c in by_id]


def coverage(chunks, gold):
    groups = _common.evidence_groups(gold)
    if not groups:
        return None
    hit = sum(any(_common.unit_matches(c, u, "page") for c in chunks for u in units) for units in groups.values())
    return hit / len(groups)


def analyse(run, gold):
    events = run.get("events") or []
    calls = run.get("llm_calls") or []
    plan = [c for c in calls if c["stage"] == "understand"]
    prunes = [e for e in events if e["kind"] == "prune" and e.get("changed")]
    evidence = run.get("evidence") or []
    comp = coverage(cited_chunks(run), gold)
    drafted = any(c["stage"] == "draft" for c in calls)
    supported = len((run.get("coverage") or {}).get("supported") or [])
    delivered = coverage(evidence, gold)
    if comp == 1:
        cat = "ok"
    elif run.get("abstained") and not evidence:
        cat = "abstención: la auditoría descartó toda la evidencia" if not drafted else "abstención sin evidencia"
    elif run.get("abstained"):
        cat = "abstención por poda"
    elif not delivered:
        cat = "gold no entregado"
    elif comp and comp > 0:
        cat = "parcial"
    else:
        cat = "gold entregado, no citado"
    return {
        "cat": cat, "comp": comp, "delivered": delivered,
        "abst": bool(run.get("abstained")),
        "plan_cut": bool(plan) and plan[0]["done_reason"] == "length",
        "plan_tokens": plan[0]["completion_tokens"] if plan else None,
        "rounds": run.get("rounds"), "repairs": run.get("repairs"),
        "evidence": len(evidence), "docs": len({e.get("filename") for e in evidence}),
        "pruned": sum(e.get("claims_before", 0) - e.get("claims_after", 0) for e in prunes),
        "drafted": drafted, "supported": supported,
        "tokens": sum(c["completion_tokens"] for c in calls),
        "latency": run.get("latency_seconds"),
        "missing": len((run.get("coverage") or {}).get("missing") or []),
    }


def load(label, condition, ids):
    path = _common.results_dir(label) / "runs.jsonl"
    runs = {}
    for r in _common.read_jsonl(path):
        if r["condition"] == condition and r["qid"] in ids and not r.get("error"):
            runs[r["qid"]] = r
    return runs


def model_of(label):
    meta = json.loads((_common.results_dir(label) / "run_meta.json").read_text())
    return meta["settings"]["LLM_MODEL"]


def replay_plan(model, question, settings):
    """La llamada de build_research_plan, directa a Ollama."""
    from app.rag.retriever import ResearchBrief
    no_think = "/no_think\n" if settings.LLM_DISABLE_THINKING else ""
    system = (no_think +
        "Convert the request into a research brief. Separate the substantive question, evidence facets, "
        "requested deliverables, and evidence constraints. Preserve the user's language. Create no more "
        "than six atomic facets. A facet must be a question answerable from document content; formatting, "
        "roles, report sections, citation instructions, abstracts, and keywords belong in deliverables "
        "or constraints and must never be facets. Do not answer the question. "
        "Return only one JSON object with this exact shape: "
        '{"main_question":"...","facets":["..."],"deliverables":["..."],"constraints":["..."]}.')
    body = {"model": model, "stream": False, "format": "json", "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "options": {"temperature": 0, "num_predict": settings.RETRIEVAL_PLANNER_MAX_TOKENS,
                        "num_ctx": settings.LLM_CONTEXT_WINDOW}}
    if settings.LLM_DISABLE_THINKING:
        body["think"] = False
    req = urllib.request.Request(settings.OLLAMA_BASE_URL.rstrip("/") + "/api/chat",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=300))
    text = out["message"]["content"]
    # ATLAS lee la salida con el PydanticOutputParser de LangChain (json_mode), que repara JSON
    # incompleto (parse_partial_json) y tolera caracteres sobrantes; se usa ese mismo parser.
    from langchain_core.output_parsers import PydanticOutputParser
    base = {"tokens": out.get("eval_count"), "done": out.get("done_reason"), "text": text,
            "cut": out.get("done_reason") == "length"}
    try:
        ResearchBrief.model_validate_json(text)
        base["strict"] = True
    except Exception:  # noqa: BLE001
        base["strict"] = False
    # Corte dentro de la lista de facetas: la última faceta queda a medias.
    base["cut_in_facets"] = base["cut"] and '"deliverables"' not in text
    try:
        brief = PydanticOutputParser(pydantic_object=ResearchBrief).parse(text)
        seen, facets = set(), []
        for f in brief.facets:  # _dedupe_queries + RESEARCH_MAX_FACETS, como build_research_plan
            k = " ".join(f.split()).lower()
            if k and k not in seen:
                seen.add(k); facets.append(f)
        facets = facets[: settings.RESEARCH_MAX_FACETS]
        return {**base, "ok": True, "facets": len(facets)}
    except Exception as exc:  # noqa: BLE001 - lo que ATLAS no lee lleva al plan de reserva
        return {**base, "ok": False, "facets": 1, "error": str(exc).splitlines()[0][:120]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label_a")
    ap.add_argument("label_b")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--condition", default="C5")
    ap.add_argument("--replay-plan", action="store_true")
    ap.add_argument("--output")
    args = ap.parse_args()
    _common.bootstrap()

    questions = {q["id"]: q for q in _common.load_questions(Path(args.dataset))}
    A, B = args.label_a, args.label_b
    runs = {lab: load(lab, args.condition, questions) for lab in (A, B)}
    qids = [q for q in questions if q in runs[A] and q in runs[B]]
    rows = {lab: {q: analyse(runs[lab][q], questions[q]["gold"]) for q in qids} for lab in (A, B)}
    out = []
    p = out.append

    p(f"# Análisis de fallos: {A} frente a {B} ({args.condition}, {len(qids)} preguntas)\n")
    p(f"- {A}: `{model_of(A)}`\n- {B}: `{model_of(B)}`\n")
    p("## Resumen\n")
    p(f"| | {A} | {B} |\n|---|---|---|")
    def agg(fn, fmt="{:.2f}"):
        return " | ".join(fmt.format(fn([rows[lab][q] for q in qids])) for lab in (A, B))
    mean = lambda xs: sum(xs) / len(xs) if xs else 0
    p(f"| completitud (gold citado) | {agg(lambda rs: mean([r['comp'] or 0 for r in rs]), '{:.3f}')} |")
    p(f"| gold en la evidencia entregada | {agg(lambda rs: mean([r['delivered'] or 0 for r in rs]), '{:.3f}')} |")
    p(f"| abstenciones | {agg(lambda rs: sum(r['abst'] for r in rs), '{}')} |")
    if args.condition == "C5":
        p(f"| planificación cortada por longitud | {agg(lambda rs: sum(r['plan_cut'] for r in rs), '{}')} |")
        p(f"| rondas (media) | {agg(lambda rs: mean([r['rounds'] or 0 for r in rs]))} |")
        p(f"| facetas sin cubrir al final (media) | {agg(lambda rs: mean([r['missing'] for r in rs]))} |")
        p(f"| auditoría: ninguna faceta cubierta | {agg(lambda rs: sum(r['supported'] == 0 for r in rs), '{}')} |")
        p(f"| … y aun así conserva evidencia y redacta | {agg(lambda rs: sum(r['supported'] == 0 and r['drafted'] for r in rs), '{}')} |")
        p(f"| sin redacción (evidencia vacía tras la auditoría) | {agg(lambda rs: sum(not r['drafted'] for r in rs), '{}')} |")
    p(f"| pasajes entregados (media) | {agg(lambda rs: mean([r['evidence'] for r in rs]), '{:.1f}')} |")
    p(f"| documentos distintos (media) | {agg(lambda rs: mean([r['docs'] for r in rs]), '{:.1f}')} |")
    p(f"| afirmaciones podadas (total) | {agg(lambda rs: sum(r['pruned'] for r in rs), '{}')} |")
    p(f"| tokens generados (media) | {agg(lambda rs: mean([r['tokens'] for r in rs]), '{:.0f}')} |")

    p("\n## Tipos de resultado\n")
    p(f"| Tipo | {A} | {B} |\n|---|---|---|")
    for cat in CATEGORIES:
        a = sum(rows[A][q]["cat"] == cat for q in qids)
        b = sum(rows[B][q]["cat"] == cat for q in qids)
        if a or b:
            p(f"| {cat} | {a} | {b} |")

    if args.condition == "C5":
        p("\n## Planificación cortada y resultado\n")
        p(f"| | {A} | {B} |\n|---|---|---|")
        for cut, name in ((True, "cortada"), (False, "completa")):
            cells = []
            for lab in (A, B):
                rs = [rows[lab][q] for q in qids if rows[lab][q]["plan_cut"] == cut]
                cells.append(f"{len(rs)} preg.: completitud {mean([r['comp'] or 0 for r in rs]):.2f}, "
                             f"{sum(r['abst'] for r in rs)} abst." if rs else "—")
            p(f"| planificación {name} | {cells[0]} | {cells[1]} |")

    replay = {}
    if args.replay_plan and args.condition == "C5":
        from app.config import get_settings
        settings = get_settings()
        for lab in (A, B):
            model = model_of(lab)
            replay[lab] = {}
            for q in qids:
                replay[lab][q] = replay_plan(model, questions[q]["question"], settings)
                r = replay[lab][q]
                print(f"  replay {model} {q}: {'ok' if r['ok'] else 'FALLA'} "
                      f"({r['tokens']} tok, {r['done']}, {r['facets']} facetas"
                      f"{', corte en facetas' if r['cut_in_facets'] else ''})", file=sys.stderr)
        p(f"\n## Planificación repetida (límite {settings.RETRIEVAL_PLANNER_MAX_TOKENS} tokens)\n")
        p("Se lee con el mismo parser que ATLAS (LangChain, que repara JSON incompleto). Solo si ni así se "
          "puede leer, ATLAS usa el plan de reserva: una sola faceta con la pregunta literal.\n")
        p(f"| | {A} | {B} |\n|---|---|---|")
        for lab_cells in [("salida cortada por longitud", lambda r: r["cut"]),
                          ("… con el corte dentro de las facetas", lambda r: r["cut_in_facets"]),
                          ("JSON estrictamente válido", lambda r: r["strict"]),
                          ("plan legible para ATLAS", lambda r: r["ok"]), ("plan de reserva", lambda r: not r["ok"])]:
            name, fn = lab_cells
            p(f"| {name} | " + " | ".join(str(sum(fn(replay[lab][q]) for q in qids)) for lab in (A, B)) + " |")
        p("| tokens de la planificación (media) | " + " | ".join(
            f"{mean([replay[lab][q]['tokens'] or 0 for q in qids]):.0f}" for lab in (A, B)) + " |")
        p("| facetas usadas (media, plan legible) | " + " | ".join(
            f"{mean([replay[lab][q]['facets'] for q in qids if replay[lab][q]['ok']] or [0]):.1f}" for lab in (A, B)) + " |")
        p(f"\n### Completitud según el número de facetas del plan repetido\n")
        p(f"| Facetas | {A} | {B} |\n|---|---|---|")
        for lo, hi, name in ((1, 2, "1–2"), (3, 4, "3–4"), (5, 9, "5 o más")):
            cells = []
            for lab in (A, B):
                rs = [rows[lab][q] for q in qids if lo <= replay[lab][q]["facets"] <= hi]
                cells.append(f"{len(rs)} preg.: completitud {mean([r['comp'] or 0 for r in rs]):.2f}, "
                             f"{sum(r['abst'] for r in rs)} abst." if rs else "—")
            p(f"| {name} | {cells[0]} | {cells[1]} |")
        for lab in (A, B):
            rs_ok = [rows[lab][q] for q in qids if replay[lab][q]["ok"]]
            rs_fb = [rows[lab][q] for q in qids if not replay[lab][q]["ok"]]
            p(f"\n{lab}: con plan legible, completitud {mean([r['comp'] or 0 for r in rs_ok]):.2f} "
              f"y {sum(r['abst'] for r in rs_ok)} abstenciones en {len(rs_ok)} preguntas; con plan de reserva, "
              f"{mean([r['comp'] or 0 for r in rs_fb]):.2f} y {sum(r['abst'] for r in rs_fb)} en {len(rs_fb)}.")

    p("\n## Por pregunta\n")
    p("comp = completitud; entr = gold en la evidencia entregada; plan = tokens de planificación (✂ = cortada); "
      "R = rondas; ev = pasajes; pod = afirmaciones podadas.\n")
    head = f"| Pregunta | {A} | {B} |" + (" Plan repetido |" if replay else "")
    p(head + "\n|---|---|---|" + ("---|" if replay else ""))
    def cell(r):
        plan = (f"{r['plan_tokens']}{'✂' if r['plan_cut'] else ''}" if r["plan_tokens"] is not None else "—")
        return (f"{r['cat']}; comp {r['comp'] if r['comp'] is not None else '—'}, entr {r['delivered'] or 0:.1f}, "
                f"plan {plan}, R {r['rounds']}, ev {r['evidence']}, pod {r['pruned']}")
    for q in qids:
        a, b = rows[A][q], rows[B][q]
        mark = " ◀" if (a["comp"] or 0) != (b["comp"] or 0) or a["abst"] != b["abst"] else ""
        line = f"| {q}{mark} | {cell(a)} | {cell(b)} |"
        if replay:
            line += " " + " / ".join((f"{replay[lab][q]['facets']} fac.{' ✂' if replay[lab][q]['cut'] else ''}"
                                      if replay[lab][q]["ok"] else "reserva") for lab in (A, B)) + " |"
        p(line)

    diff = [q for q in qids if (rows[A][q]["comp"] or 0) != (rows[B][q]["comp"] or 0) or rows[A][q]["abst"] != rows[B][q]["abst"]]
    p(f"\n◀ = el resultado difiere entre los modelos ({len(diff)} preguntas).")
    for q in diff:
        p(f"\n### {q}: {questions[q]['question']}\n")
        p(f"Referencia: {questions[q].get('reference', '')}\n")
        for lab in (A, B):
            ans = " ".join((runs[lab][q].get("answer") or "").split())
            p(f"- **{lab}** ({rows[lab][q]['cat']}): {ans[:500]}{'…' if len(ans) > 500 else ''}")
            if replay and not replay[lab][q]["ok"]:
                p(f"  - plan repetido ilegible ({replay[lab][q].get('error')}); fin de la salida: "
                  f"`…{replay[lab][q]['text'][-120:].replace(chr(10), ' ')}`")

    text = "\n".join(out) + "\n"
    if args.output:
        Path(args.output).write_text(text)
        print(f"Guardado en {args.output}", file=sys.stderr)
    print(text)


if __name__ == "__main__":
    main()
