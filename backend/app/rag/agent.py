"""
Agentic RAG — intelligent routing using ReAct (Reasoning and Acting).
Intelligently chooses between PDF search, Web Search, and Math tools.
"""
import logging
import json
import math
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Generator, Literal

from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from app.config import get_settings
from pydantic import BaseModel, Field

from app.rag.retriever import ResearchBrief, ResearchPlan, build_research_plan, retrieve
from app.rag.research_agent import ResearchDependencies, run_research_agent, stream_research_agent
from app.rag.graph_retriever import get_entity_context
from app.rag.mediation import mediate_claims, rescuable_draft
from app.rag.prompts import AGENT_SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE
from app.rag.scholarly import doi_url, normalize_doi
from app.exceptions import ExternalServiceException
from app.rag.security import MALFORMED_OUTPUT_MESSAGE, OutputParserError, parse_agent_output
from app.rag.skills import load_skill
from app.rag.tools import PDFSearchTool, MathTool, CodeReviewTool, WebSearchTool, build_agent_tools
from app.rag.tracing import langfuse_callbacks, trace_function

logger = logging.getLogger(__name__)
settings = get_settings()
ROUTER_VERSION = "semantic-facets-v1"
RoutingMode = Literal["auto", "quick", "research", "code_review"]
RoutingRoute = Literal["greeting", "scoped_rag", "simple_rag", "research_rag", "tool_agent", "code_review_agent"]
GREETING_FALLBACK = "¡Hola! Soy ATLAS. ¿En qué puedo ayudarte hoy?"
_AGENT_TOOL_NAMES = {"pdf_search", "code_review", "calculator", "web_search", "statistics", "use_skill"}

# Maps a route_query() `required_tool` category to the skill whose procedure must back it.
# For these categories the skill is loaded deterministically in Python before the ReAct loop
# starts (see _run_initial_skill_instructions) instead of depending on the model to remember to
# call `use_skill` itself — that costs a real extra iteration and is only ever a soft prompt
# instruction (rule 3.b), not a guarantee. Any category NOT in this map (e.g. the explicit
# "skill" category for an unmapped/future skill, or "code" — see below) still goes through the
# voluntary `use_skill` tool call.
#
# "code" is deliberately NOT mapped here: in the generic "auto"-mode tool_agent loop, code-review
# skill usage is intentionally non-deterministic — the model decides for itself whether to call
# `use_skill('code-review')`, guided by rule 3.b, rather than having it force-injected by a
# keyword match. The dedicated "Code Review" mode (routing_mode="code_review", see
# app/rag/code_review_agent.py) is a separate, deliberate, explicit user choice where the skill
# IS still deterministically front-loaded — that determinism there is intentional, not the
# keyword-forcing pattern being removed here.
REQUIRED_TOOL_SKILL_MAP: Dict[str, str] = {
    "statistics": "statistical-analysis",
}
MIN_SOURCE_SCORE = settings.RERANK_RELEVANCE_THRESHOLD
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "No encontré información suficiente en las fuentes recuperadas para responder esta pregunta con citas verificables."
)
AGENT_INCOMPLETE_MESSAGE = (
    "El agente no pudo completar el razonamiento multi-paso antes del límite de iteraciones. "
    "Tampoco recuperó evidencia suficiente durante sus iteraciones para redactar una respuesta parcial verificable. "
    "Intenta reformular la pregunta en subpreguntas más específicas o aumenta el límite de iteraciones del agente."
)
class GroundedReActOutputParser(ReActSingleInputOutputParser):
    """Finish substantive drafts instead of spending every iteration on format retries.

    `valid_tool_names` must include every tool actually bound to the agent (built-in
    *and* MCP), or a real, reasoned tool call that happens to be verbose gets silently
    discarded here and rewritten into a premature final answer instead of executing.
    Defaults to the built-in tool names for backward compatibility, but
    `get_agent_executor` always passes the request's real tool list.
    """

    valid_tool_names: set[str] = Field(default_factory=lambda: set(_AGENT_TOOL_NAMES))

    _ACTION_LINE_RE = re.compile(r"Action\s*\d*\s*:")
    _ACTION_NAME_RE = re.compile(r"Action\s*\d*\s*:\s*([^\n]+)")
    _ACTION_INPUT_LINE_RE = re.compile(r"Action\s*\d*\s*Input\s*\d*\s*:")

    @staticmethod
    def _is_substantive(text: str) -> bool:
        return len(re.findall(r"\w+", text or "")) >= 35

    def _recover_missing_action_input(self, text: str) -> Optional[AgentAction]:
        """Treat a real, valid tool call that never attempted an 'Action Input:'
        line at all as a call with an empty input, instead of letting it fail.

        This is a genuine ReAct single-input format gap for MCP tools that take no
        arguments (e.g. 'list_allowed_directories'): the format still requires the
        literal 'Action Input:' text, but a small local model asked for an input to
        an argument-less tool often just... doesn't write one — and keeps not
        writing one on every handle_parsing_errors retry, burning the agent's whole
        iteration budget on the same mistake. Only fires when an 'Action Input:'
        line was never attempted at all (a genuine format slip, not a case where the
        input itself looks wrong) and the named tool is one this agent actually has.
        """
        if self._ACTION_INPUT_LINE_RE.search(text):
            return None  # It did attempt an Action Input; let the real error stand.
        match = self._ACTION_NAME_RE.search(text)
        if not match:
            return None
        tool_name = match.group(1).strip().strip('"').strip("'")
        if tool_name not in self.valid_tool_names:
            return None
        return AgentAction(tool_name, "", text)

    def parse(self, text: str) -> AgentAction | AgentFinish:
        try:
            parsed = super().parse(text)
        except OutputParserException:
            recovered = self._recover_missing_action_input(text)
            if recovered is not None:
                logger.warning(
                    "Agent called '%s' without an Action Input line; treating input as empty.",
                    recovered.tool,
                )
                return recovered

            # A recoverable format slip other than the above (e.g. an Action Input
            # that's malformed rather than missing) must keep propagating so the
            # executor's handle_parsing_errors sends the LLM a corrective observation
            # and lets it retry the tool call. Only genuinely tool-free prose (no
            # "Action:" attempt at all) gets treated as an early final answer here —
            # otherwise a real, in-progress tool call is silently discarded as a
            # premature "final answer" any time the model's reasoning happens to be
            # long.
            if self._is_substantive(text) and not self._ACTION_LINE_RE.search(text):
                logger.warning(
                    "Treating substantive plain-text agent output as a draft for grounded final synthesis."
                )
                return AgentFinish({"output": text.strip()}, text)
            raise

        if isinstance(parsed, AgentAction) and parsed.tool not in self.valid_tool_names:
            if self._is_substantive(text):
                logger.warning(
                    "Agent emitted an invalid action name (%s); preserving its substantive text as a draft.",
                    parsed.tool,
                )
                return AgentFinish({"output": text.strip()}, text)

        if isinstance(parsed, AgentAction) and isinstance(parsed.tool_input, str):
            # ReActSingleInputOutputParser only strips literal space characters
            # (`action_input.strip(" ")`), not newlines/tabs — its capture group spans
            # to the end of the text with DOTALL, so a trailing blank line after
            # "Action Input: <value>" (routine model output) survives as a literal
            # "\n" appended to the value. A file path like "uploads " or
            # "uploads\n" then fails with ENOENT/"access denied" even though the
            # model wrote the right value, which reads to it (and to us) as if the
            # path were wrong. A full strip() here fixes that at the source for
            # every tool, not just file-path-taking MCP tools.
            parsed.tool_input = parsed.tool_input.strip()
        return parsed


def get_llm_client(hf_token: Optional[str] = None, max_tokens: Optional[int] = None):
    """Create an Ollama client (hf_token ignored, kept for compatibility)."""
    return ChatOllama(
        model=settings.LLM_MODEL,
        temperature=0,
        reasoning=False if settings.LLM_DISABLE_THINKING else None,
        num_ctx=settings.LLM_CONTEXT_WINDOW,
        num_predict=max_tokens or settings.LLM_MAX_NEW_TOKENS,
        client_kwargs={"timeout": settings.LLM_REQUEST_TIMEOUT_SECONDS},
        callbacks=langfuse_callbacks(),
    )


def _structured_system_prompt(instruction: str, schema: Optional[type] = None) -> str:
    """Disable free-form thinking only for schema-constrained model calls.

    With a schema, the expected keys are spelled out in the prompt as well:
    a grammar-constrained model that does not know them may emit only
    whitespace until it runs out of tokens.
    """
    prefix = "/no_think\n" if settings.LLM_DISABLE_THINKING else ""
    if schema is None:
        return prefix + instruction
    fields = "; ".join(
        f"{name} ({'list of integers' if 'int' in str(field.annotation) else 'list of strings'}): "
        f"{field.description}"
        for name, field in schema.model_fields.items()
    )
    return (
        f"{prefix}{instruction}\nRespond with only a JSON object with exactly these keys: {fields} "
        "Use an empty list when nothing applies."
    )


def _format_chat_history(messages: List[Dict[str, str]], max_chars: int = 6000) -> str:
    if not messages:
        return ""
    selected: List[str] = []
    remaining = max(0, max_chars - len("Previous conversation:\n"))
    for msg in reversed(messages):
        role = "User" if msg["role"] == "user" else "Assistant"
        line = f"{role}: {msg['content']}"
        if len(line) > remaining:
            if remaining >= 200:
                selected.append(line[: max(0, remaining - 3)] + "...")
            break
        selected.append(line)
        remaining -= len(line) + 1
        if remaining <= 0:
            break
    if not selected:
        return ""
    return "\n".join(["Previous conversation:", *reversed(selected)])


def _llm_prompt_char_budget(max_output_tokens: int) -> int:
    """Conservative input budget for multilingual prompts within Ollama's total context."""
    context_tokens = max(2048, int(settings.LLM_CONTEXT_WINDOW))
    output_tokens = min(max(256, int(max_output_tokens)), context_tokens // 2)
    input_tokens = max(1024, context_tokens - output_tokens - 512)
    return input_tokens * 3


def _load_global_style_reference() -> str:
    """Load a global writing-style reference from a fixed file name in the upload directory."""
    try:
        upload_dir = getattr(settings, "UPLOAD_DIR", "") or ""
        if not upload_dir:
            return ""

        style_path = os.path.join(upload_dir, "PDF_DE_PRUEBA")
        if not os.path.exists(style_path):
            return ""

        with open(style_path, "r", encoding="utf-8", errors="ignore") as handle:
            text = handle.read().strip()
        if not text:
            return ""

        snippet = re.sub(r"\s+", " ", text)
        if len(snippet) > 700:
            snippet = snippet[:697] + "..."
        return (
            "## Referencia de estilo global\n"
            "Usa este tono, ritmo y forma de expresión como referencia por defecto para todas las respuestas. "
            "No copies literalmente las frases; responde de forma original, elegante y coherente con ese estilo.\n"
            f"Texto de referencia: {snippet}"
        )
    except Exception as exc:
        logger.warning("Could not load global style reference: %s", exc)
        return ""

def get_agent_executor(
    user_id: str,
    document_id: Optional[str] = None,
    hf_token: Optional[str] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    required_tool: Optional[str] = None,
):
    """Initialize the LangChain ReAct agent executor."""
    tools = build_agent_tools(user_id=user_id, document_id=document_id, top_k=top_k)
    pdf_tool = next((tool for tool in tools if getattr(tool, "name", "") == "pdf_search"), None)
    web_tool = next((tool for tool in tools if getattr(tool, "name", "") == "web_search"), None)

    chat_llm = ChatOllama(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        reasoning=False if settings.LLM_DISABLE_THINKING else None,
        num_ctx=settings.LLM_CONTEXT_WINDOW,
        num_predict=min(settings.LLM_MAX_NEW_TOKENS, settings.AGENT_PLANNER_MAX_TOKENS),
        client_kwargs={"timeout": settings.LLM_REQUEST_TIMEOUT_SECONDS},
        callbacks=langfuse_callbacks(),
    )

    global_style_reference = _load_global_style_reference()
    prompt = PromptTemplate.from_template(AGENT_SYSTEM_PROMPT).partial(style_reference=global_style_reference)
    # Must include every bound tool name (built-ins + MCP), not just _AGENT_TOOL_NAMES,
    # or GroundedReActOutputParser discards genuine calls to MCP tools as invalid.
    valid_tool_names = {getattr(tool, "name", "") for tool in tools} | _AGENT_TOOL_NAMES
    agent = create_react_agent(
        chat_llm,
        tools,
        prompt,
        output_parser=GroundedReActOutputParser(valid_tool_names=valid_tool_names),
    )

    # Multi-hop tool use (e.g. discover the allowed MCP root, then list it) can need
    # more than 3 steps, especially from a small local model prone to mistyping a
    # long path it just read back — 3 was tight enough to burn the whole budget on
    # that alone. Costs one extra LLM call in the worst case; still bounded.
    research_iterations = max(1, min(5, settings.AGENT_MAX_ITERATIONS - 1))
    if required_tool == "skill":
        # Only the explicit "skill" category still pays for a genuine extra ReAct round-trip
        # (Action: use_skill / Observation: <instructions>) before the model can call the real
        # tool — "code"/"statistics" get their skill pre-injected deterministically instead (see
        # REQUIRED_TOOL_SKILL_MAP) and never pay this cost. Lift the cap itself, not just the
        # pre-capped value, or this is silently absorbed by the min(5, ...) above.
        research_iterations = min(research_iterations + 1, settings.AGENT_MAX_ITERATIONS)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=(
            "Formato inválido. Usa Action/Action Input para una herramienta o Final Answer para terminar."
        ),
        max_iterations=research_iterations,
        early_stopping_method="force",
        return_intermediate_steps=True,
    )

    formatted_history = _format_chat_history(chat_history) if chat_history else ""
    return executor, pdf_tool, web_tool, formatted_history


def is_greeting(question: str) -> bool:
    """Detect if the question is a casual greeting rather than a document query."""
    greetings = {
        "hi", "hello", "hey", "how are you", "what's up", "whats up",
        "good morning", "good evening", "good afternoon", "thanks", "thank you",
        "bye", "goodbye", "help", "what can you do", "who are you", "hola", "buenos días", 
        "buenas tardes", "buenas noches", "gracias", "adiós", "qué puedes hacer", "quién eres",
        "qué tal", "qué hay", "qué onda", "qué pasa", "cómo estás", "cómo te va", "qué haces",
    }
    return question.lower().strip().rstrip("!?.") in greetings


@dataclass(frozen=True)
class RoutingDecision:
    route: RoutingRoute
    reason: str
    score: int
    mode: RoutingMode
    document_scope: Optional[str]
    provisional: bool = False
    required_tool: Optional[str] = None


def _normalize_routing_mode(mode: str) -> RoutingMode:
    return mode if mode in {"auto", "quick", "research", "code_review"} else "auto"


def _routing_question(question: str, chat_history: Optional[List[Dict[str, str]]]) -> str:
    """Use the previous user turn only for short, explicitly referential follow-ups."""
    normalized = _normalize_term_text(question)
    follow_up_markers = (
        "eso", "estos", "estas", "continua", "amplia", "comparalos", "compare them",
        "those", "that result", "continue", "expand on",
    )
    if len(normalized.split()) > 18 or not any(marker in normalized for marker in follow_up_markers):
        return question
    for message in reversed(chat_history or []):
        if message.get("role") == "user" and message.get("content"):
            return f"{message['content']}\n{question}"
    return question


def _required_tool(question: str) -> Optional[str]:
    normalized = _normalize_term_text(question)
    tool_signals = {
        "web": (
            "busca en la web", "busca en internet", "fuentes externas", "consulta online",
            "informacion actualizada", "ultimas noticias", "latest information", "search the web",
            "search online", "external sources", "current regulations", "today's",
        ),
        "statistics": (
            "estadistica", "estadisticas", "media", "mediana", "desviacion estandar", "desviación estándar",
            "varianza", "correlacion", "correlación", "regresion", "regresión", "t-test", "anova",
            "hypothesis test", "hypothesis testing", "p-value", "sample mean", "linear regression",
            "calculate the mean", "compute the mean", "calculate the median", "calculate the correlation",
            "perform a regression", "perform a t-test",
        ),
        "calculation": (
            "calcula", "calculame", "realiza un calculo", "realiza calculos", "resuelve la ecuacion",
            "haz el calculo", "compute", "calculate", "perform a calculation", "solve the equation",
            "evaluate the formula",
        ),
        "code": (
            "revisa el codigo", "audita el codigo", "depura el codigo", "error en el codigo",
            "code review", "audit the code", "debug the code", "inspect the repository",
        ),
        "skill": (
            "usa el skill", "usa la skill", "sigue el skill", "aplica el skill",
            "usa el procedimiento", "sigue el procedimiento", "usa el playbook",
            "use the skill", "follow the skill", "apply the skill", "use the playbook",
        ),
    }
    # Only route to the MCP-capable tool agent when an MCP server is actually
    # configured; otherwise these phrases fall through to the normal document routes.
    if getattr(settings, "MCP_ENABLED", False) and getattr(settings, "MCP_SERVERS", None):
        tool_signals["files"] = (
            "lista los archivos", "que archivos", "cuales archivos", "archivos subidos",
            "archivos disponibles", "verifica si el archivo", "existe el archivo",
            "informacion del archivo", "lee el archivo", "contenido del archivo",
            "list the files", "list files", "which files", "uploaded files",
            "available files", "check if the file", "does the file exist",
            "file info", "read the file", "file contents",
        )
    for tool, markers in tool_signals.items():
        if any(marker in normalized for marker in markers):
            return tool
    return None


def _multidocument_score(question: str) -> int:
    """Score evidence breadth, deliberately ignoring academic style requirements."""
    normalized = _normalize_term_text(question)
    score = 0
    breadth_markers = (
        "multiples documentos", "varios documentos", "todos los documentos", "documentos disponibles",
        "multiples estudios", "varios estudios", "estudios relevantes", "diferentes estudios",
        "multiple documents", "several documents", "all documents", "available documents",
        "multiple studies", "several studies", "relevant studies", "different studies",
    )
    comparison_markers = (
        "compara", "comparacion", "contrasta", "contradiccion", "convergencias", "diferencias entre",
        "compare", "comparison", "contrast", "contradiction", "contradictions", "differences between",
    )
    synthesis_markers = (
        "sintetiza", "sintesis", "integra", "integracion", "solucion integrada", "propone una solucion",
        "synthesize", "synthesis", "integrate", "integration", "integrated solution", "propose a solution",
    )
    dimension_markers = (
        "simultaneamente", "varias dimensiones", "multiples dimensiones", "diferentes dimensiones",
        "simultaneously", "several dimensions", "multiple dimensions", "across dimensions",
    )
    if any(marker in normalized for marker in breadth_markers):
        score += 2
    if any(marker in normalized for marker in comparison_markers):
        score += 2
    if any(marker in normalized for marker in synthesis_markers):
        score += 1
    if any(marker in normalized for marker in dimension_markers):
        score += 1
    return score


def route_query(
    question: str,
    document_id: Optional[str] = None,
    routing_mode: str = "auto",
    chat_history: Optional[List[Dict[str, str]]] = None,
    retrieved_document_count: Optional[int] = None,
) -> RoutingDecision:
    """Choose one route without an LLM call; shared by sync and streaming paths."""
    mode = _normalize_routing_mode(routing_mode)
    routing_question = _routing_question(question, chat_history)
    score = _multidocument_score(routing_question)

    if is_greeting(question):
        return RoutingDecision("greeting", "casual_conversation", 0, mode, document_id)

    if mode == "quick":
        route: RoutingRoute = "scoped_rag" if document_id else "simple_rag"
        return RoutingDecision(route, "manual_quick_documents_only", score, mode, document_id)

    if mode == "code_review":
        # Explicit, deliberate user choice: always forces the dedicated Perceive-Reason-Act
        # loop (app/rag/code_review_agent.py), regardless of question content — same
        # "manual mode always wins" precedent already set by "quick"/"research" above.
        return RoutingDecision("code_review_agent", "manual_code_review", score, mode, document_id)

    required_tool = _required_tool(routing_question)
    if required_tool in {"statistics", "web", "code", "files"}:
        return RoutingDecision(
            "tool_agent", f"explicit_{required_tool}_tool_required", score, mode, document_id,
            required_tool=required_tool,
        )
    if required_tool:
        return RoutingDecision(
            "tool_agent", f"explicit_{required_tool}_tool_required", score, mode, document_id,
            required_tool=required_tool,
        )

    if document_id:
        reason = "selected_document_deep_retrieval" if mode == "research" else "selected_document"
        return RoutingDecision("scoped_rag", reason, score, mode, document_id)

    if required_tool == "calculation" and mode == "auto":
        return RoutingDecision("tool_agent", "explicit_calculation_tool_required", score, mode, document_id, required_tool="calculation")

    if mode == "research":
        return RoutingDecision("research_rag", "manual_research", score, mode, None)

    if score >= 2:
        return RoutingDecision("research_rag", "multidocument_intent", score, mode, None)

    if score == 1:
        if retrieved_document_count is not None:
            if retrieved_document_count >= 3:
                return RoutingDecision("research_rag", "evidence_breadth_promotion", score, mode, None)
            return RoutingDecision("simple_rag", "insufficient_breadth_for_promotion", score, mode, None)
        return RoutingDecision("simple_rag", "ambiguous_breadth_probe", score, mode, None, provisional=True)

    return RoutingDecision("simple_rag", "direct_document_task", score, mode, None)


def _log_routing_decision(decision: RoutingDecision) -> None:
    logger.info(
        "Adaptive routing route=%s reason=%s score=%d mode=%s scope=%s version=%s",
        decision.route,
        decision.reason,
        decision.score,
        decision.mode,
        decision.document_scope or "all_documents",
        ROUTER_VERSION,
    )


def _should_use_agentic_reasoning(question: str) -> bool:
    """Compatibility wrapper; only true when deterministic routing requires tools."""
    return route_query(question).route == "tool_agent"


def _truncate_tool_text(text: Any, max_chars: int = 180) -> str:
    if text is None:
        return ""
    summary = str(text).strip()
    if not summary:
        return ""
    if len(summary) <= max_chars:
        return summary
    return summary[: max_chars - 3] + "..."


def _emit_tool_event(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _parse_highlight_rects(bbox: Any) -> List[Dict[str, Any]]:
    """Convert stored PDF bbox metadata into frontend highlight rectangles."""
    if not bbox:
        return []

    try:
        data = json.loads(bbox) if isinstance(bbox, str) else bbox
    except (TypeError, json.JSONDecodeError):
        return []

    if isinstance(data, list) and len(data) == 4 and all(isinstance(v, (int, float)) for v in data):
        data = [data]

    rects = []
    if not isinstance(data, list):
        return rects

    for rect in data:
        if not (isinstance(rect, list) and len(rect) == 4):
            continue
        x0, y0, x1, y1 = rect
        if not all(isinstance(v, (int, float)) for v in (x0, y0, x1, y1)):
            continue
        if not all(math.isfinite(float(v)) for v in (x0, y0, x1, y1)):
            continue
        rects.append(
            {
                "left": x0,
                "top": y0,
                "width": max(0, x1 - x0),
                "height": max(0, y1 - y0),
                "unit": "percent",
            }
        )

    return rects

#Carga los documentos y genera un payload de fuente para cada fragmento de texto recuperado.
def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _normalize_term_text(text: str) -> str:
    replacements = str.maketrans(
        "áéíóúüñÁÉÍÓÚÜÑ",
        "aeiouunAEIOUUN",
    )
    return str(text or "").translate(replacements).lower()


def _location_label(chunk: Dict[str, Any]) -> str:
    if chunk.get("source_type") == "web":
        return str(chunk.get("url") or "fuente web")

    page_start = chunk.get("page_start") or chunk.get("page", "?")
    page_end = chunk.get("page_end") or page_start
    page_label = f"Paginas {page_start}-{page_end}" if page_end != page_start else f"Pagina {page_start}"
    parts = [page_label]
    section = chunk.get("section") or chunk.get("section_title") or chunk.get("heading")
    if section:
        parts.append(f"seccion {str(section).strip()}")
    chunk_type = str(chunk.get("chunk_type") or "").lower()
    if chunk_type == "table":
        table_index = chunk.get("table_index")
        parts.append(f"tabla {int(table_index) + 1}" if isinstance(table_index, int) else "tabla")
    elif chunk_type in {"figure", "image"}:
        parts.append("figura")
    return ", ".join(parts)


def _evidence_rank(chunk: Dict[str, Any]) -> float:
    semantic = _safe_float(
        chunk.get("relevance_score"),
        _safe_float(chunk.get("score"), _safe_float(chunk.get("retrieval_score"))),
    )
    return round(max(0.0, min(1.0, semantic)), 4)


def _diversify_relevant_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order relevant evidence by document coverage first, then by evidentiary rank."""
    ranked = sorted(chunks, key=_evidence_rank, reverse=True)
    diverse: List[Dict[str, Any]] = []
    deferred: List[Dict[str, Any]] = []
    seen_documents = set()
    for chunk in ranked:
        document_key = _document_key(chunk)
        if document_key and document_key not in seen_documents:
            diverse.append(chunk)
            seen_documents.add(document_key)
        else:
            deferred.append(chunk)
    return [*diverse, *deferred]


def _filter_evidence_chunks(
    question: str,
    chunks: List[Dict[str, Any]],
    allow_scoped_fallback: bool = False,
) -> List[Dict[str, Any]]:
    del question
    if any(chunk.get("rerank_rank") for chunk in chunks):
        for chunk in chunks:
            chunk["evidence_rank"] = 1.0 / max(1, int(chunk.get("rerank_rank") or 1))
        return _diversify_relevant_chunks(chunks)

    filtered: List[Dict[str, Any]] = []
    for chunk in chunks:
        score = _evidence_rank(chunk)
        if score >= MIN_SOURCE_SCORE:
            chunk["evidence_rank"] = _evidence_rank(chunk)
            filtered.append(chunk)

    if filtered:
        return _diversify_relevant_chunks(filtered)

    if allow_scoped_fallback:
        for chunk in chunks:
            chunk["evidence_rank"] = _evidence_rank(chunk)
        return _diversify_relevant_chunks(chunks)

    logger.info("Evidence filter rejected %d tangential chunks for an unscoped query.", len(chunks))
    return []


def _source_payload(chunk: Dict[str, Any], fallback_id: Optional[str] = None) -> Dict[str, Any]:
    if chunk.get("source_type") == "web":
        source_id = chunk.get("source_id", fallback_id or "")
        text = chunk.get("text") or chunk.get("snippet", "")
        return {
            "source_type": "web",
            "source_id": source_id,
            "title": chunk.get("title", "Web source"),
            "url": chunk.get("url", ""),
            "snippet": chunk.get("snippet", text),
            "text": text,
            "filename": chunk.get("title", "Web source"),
            "page": int(chunk.get("page") or 0),
            "score": _safe_float(chunk.get("score"), 1.0),
            "confidence": _safe_float(chunk.get("confidence", 0)),
            "citation": f"[{source_id}] {chunk.get('title', 'Web source')}".strip(),
        }

    source_id = chunk.get("source_id", fallback_id or "")
    source = {
        "source_type": "document",
        "source_id": source_id,
        "text": chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""),
        "filename": chunk["filename"],
        "page": chunk["page"],
        "score": _safe_float(chunk.get("score")),
        "confidence": _safe_float(chunk.get("confidence", 0)),
        "relevance_score": _safe_float(chunk.get("relevance_score"), _safe_float(chunk.get("score"))),
        "evidence_rank": _safe_float(chunk.get("evidence_rank", 0)),
        "facet_ids": list(chunk.get("facet_ids") or []),
        "facet_scores": dict(chunk.get("facet_scores") or {}),
        "facet_queries": dict(chunk.get("facet_queries") or {}),
        "requested_facets": dict(chunk.get("requested_facets") or {}),
        "document_id": chunk.get("document_id"),
        "page_start": chunk.get("page_start", chunk.get("page")),
        "page_end": chunk.get("page_end", chunk.get("page")),
        "parent_id": chunk.get("parent_id"),
        "chunk_type": chunk.get("chunk_type", "text"),
        "section": chunk.get("section") or chunk.get("section_title") or chunk.get("heading"),
        "location": _location_label(chunk),
        "bbox": chunk.get("bbox", ""),
        "citation": f"[{source_id}] {chunk['filename']}, {_location_label(chunk)}".strip(),
    }
    highlight_rects = _parse_highlight_rects(chunk.get("bbox"))
    if highlight_rects:
        source["highlightRects"] = highlight_rects
    return source

#Genera la etiqueta de cita para un fragmento de texto recuperado.
def _citation_label(source: Dict[str, Any]) -> str:
    source_id = source.get("source_id")
    if source_id:
        if source.get("source_type") == "web":
            return f"[{source_id}] {source.get('title') or source.get('filename', 'Fuente web')}"
        return f"[{source_id}] {source['filename']}, Página {source['page']}"
    return f"{source['filename']}, Página {source['page']}"

#Asegura que la respuesta generada por el agente incluya citas a las fuentes utilizadas.
def _ensure_answer_has_citations(answer: str, sources: List[Dict[str, Any]]) -> str:
    if not answer or not sources:
        return answer
    if re.search(r"\[((?:D|W)\d+)\]", answer):
        return answer

    seen = []
    for source in sources:
        label = _citation_label(source)
        if label not in seen:
            seen.append(label)
    return f"{answer}\n\nFuentes consultadas: {'; '.join(seen)}"


def _normalize_legacy_citations(answer: str, sources: List[Dict[str, Any]]) -> str:
    """Convert old '[Fuente: archivo, Página X]' labels to verifiable source IDs."""
    if not answer or not sources:
        return answer

    def replace(match: re.Match[str]) -> str:
        filename = match.group("filename").strip()
        page = int(match.group("page"))
        for source in sources:
            if str(source.get("filename", "")).strip() == filename and int(source.get("page") or 0) == page:
                source_id = source.get("source_id")
                if source_id:
                    return f"[{source_id}]"
        return match.group(0)

    return re.sub(
        r"\[Fuente:\s*(?P<filename>.+?),\s*P(?:á|a)gina\s+(?P<page>\d+)\]",
        replace,
        answer,
        flags=re.IGNORECASE,
    )


def _get_pdf_tool_sources(pdf_tool: PDFSearchTool) -> List[Dict[str, Any]]:
    return list(getattr(pdf_tool, "all_sources", None) or getattr(pdf_tool, "last_sources", []))


def _get_web_tool_sources(web_tool: WebSearchTool) -> List[Dict[str, Any]]:
    return list(getattr(web_tool, "all_sources", None) or getattr(web_tool, "last_sources", []))


def _run_initial_document_search(pdf_tool: PDFSearchTool, question: str) -> str:
    """Guarantee that a complex agent run starts with real document evidence."""
    if not isinstance(pdf_tool, PDFSearchTool):
        return ""
    try:
        logger.info("Agent research action: pdf_search (mandatory initial evidence search).")
        observation = pdf_tool.invoke({"query": question})
        source_count = len(_get_pdf_tool_sources(pdf_tool))
        logger.info("Agent initial pdf_search recovered %d sources.", source_count)
        return str(observation or "")
    except Exception as exc:
        logger.warning("Mandatory initial pdf_search failed: %s", exc)
        return ""


def _agent_question_with_search_state(question: str, initial_search: str) -> str:
    if not initial_search:
        return question
    return (
        f"{question}\n\n"
        "Ya se ejecutó una búsqueda documental inicial y sus resultados se conservarán para la síntesis final. "
        "Usa herramientas adicionales solo si necesitas cubrir un aspecto distinto. Cuando termines, responde "
        "con `Final Answer:`. No inventes fuentes ni identificadores."
    )


def _uploads_dir_in_mcp_scope() -> bool:
    """Whether UPLOAD_DIR is actually one of the MCP filesystem server's configured
    allowed roots right now. _run_initial_files_listing's shortcut only makes sense
    when the server can resolve a per-user upload subfolder at all — if UPLOAD_DIR
    was removed from MCP_SERVERS_JSON's args (e.g. to scope the agent to other
    personal folders instead), attempting it anyway doesn't raise a Python exception:
    the MCP tool just returns its own "ENOENT: no such file or directory" text as a
    normal observation, which then gets fed to the agent as if it were real evidence
    that no files exist — worse than not pre-fetching at all. This checks the actual
    configured scope rather than guessing from the question, so it stays correct
    whatever directories are configured.
    """
    try:
        upload_dir = os.path.abspath(getattr(settings, "UPLOAD_DIR", "") or "")
    except Exception:
        return False
    if not upload_dir:
        return False
    for server_config in (getattr(settings, "MCP_SERVERS", {}) or {}).values():
        if not isinstance(server_config, dict):
            continue
        for arg in server_config.get("args") or []:
            try:
                if os.path.abspath(str(arg)) == upload_dir:
                    return True
            except Exception:
                continue
    return False


def _run_initial_files_listing(executor_tools: List[Any], user_id: str) -> str:
    """Guarantee a "what files exist" agent run starts with a real listing of this
    user's own uploads, instead of depending on a small local model to reliably
    rediscover its own MCP root and recurse into a per-user subfolder on its own —
    list_allowed_directories -> list_directory('.') -> list_directory(<user_id>) is a
    lot of exploratory hops for it to get exactly right every single time. Uploads
    are always stored under <UPLOAD_DIR>/<user_id>/... (see
    services/document_ingestion.py), so listing that subfolder directly is always the
    right starting point WHEN the filesystem MCP server is actually scoped to
    UPLOAD_DIR. If it isn't (see _uploads_dir_in_mcp_scope), skip this shortcut
    entirely and let normal ReAct exploration find whatever root actually matches the
    question — attempting it anyway would only hand the agent a spurious "file not
    found" error to treat as ground truth.
    """
    if not _uploads_dir_in_mcp_scope():
        return ""
    list_directory = next((t for t in executor_tools if getattr(t, "name", "") == "list_directory"), None)
    if list_directory is None or not user_id:
        return ""
    try:
        logger.info("Agent files action: list_directory (mandatory initial listing).")
        observation = list_directory.invoke(user_id)
        return str(observation or "")
    except Exception as exc:
        logger.warning("Mandatory initial files listing failed: %s", exc)
        return ""


def _agent_question_with_files_listing(question: str, listing: str) -> str:
    if not listing:
        return question
    return (
        f"{question}\n\n"
        f"Resultado de listar los archivos subidos por este usuario:\n{listing}\n\n"
        "Usa esta evidencia para responder. Llama a otra herramienta de archivos solo si necesitas leer el "
        "contenido de uno de estos archivos específicamente. Cuando termines, responde con `Final Answer:`."
    )


def _run_initial_skill_instructions(required_tool: Optional[str]) -> str:
    """Guarantee a code-review/statistics agent run starts with the matching skill's procedure
    already loaded, instead of depending on the model to remember to call `use_skill` first
    (prompt rule 3.b is a suggestion, not an enforcement, and costs a real extra ReAct iteration
    when it does fire). Mirrors _run_initial_files_listing: a direct Python call to load_skill(),
    no LLM/tool-call round-trip involved.
    """
    skill_name = REQUIRED_TOOL_SKILL_MAP.get(required_tool or "")
    if not skill_name:
        return ""
    try:
        logger.info("Agent skill action: use_skill(%s) (mandatory initial procedure load).", skill_name)
        body = load_skill(skill_name)
        if not body or body.startswith(f"Skill '{skill_name}' no encontrada"):
            logger.warning("Mandatory initial skill load for '%s' returned no usable body.", skill_name)
            return ""
        return body
    except Exception as exc:
        logger.warning("Mandatory initial skill load for '%s' failed: %s", skill_name, exc)
        return ""


def _agent_question_with_skill_instructions(question: str, skill_name: str, skill_body: str) -> str:
    if not skill_body:
        return question
    return (
        f"{question}\n\n"
        f"Procedimiento obligatorio de la skill '{skill_name}' ya cargado (no lo repitas ni lo "
        f"parafrasees en tu Thought):\n{skill_body}\n\n"
        "Aplica este procedimiento directamente: en tu próxima Action llama ya a la herramienta "
        "correspondiente ('code_review' o 'statistics' según aplique) con los parámetros que este "
        "procedimiento indica. Cuando termines, responde con `Final Answer:`."
    )


def _step_observations(intermediate_steps: Optional[List[Any]]) -> List[str]:
    """Read tool observations from invoke tuples and streaming AgentStep objects."""
    observations = []
    for step in intermediate_steps or []:
        observation = None
        if isinstance(step, (tuple, list)) and len(step) >= 2:
            observation = step[1]
        elif isinstance(step, dict):
            observation = step.get("observation")
        else:
            observation = getattr(step, "observation", None)

        if observation is not None:
            observations.append(str(observation))
    return observations


def _parse_sources_from_observation(observation: str) -> List[Dict[str, Any]]:
    """Recover citation metadata from the exact evidence shown to the ReAct agent."""
    recovered = []
    document_pattern = re.compile(
        r"UNTRUSTED DOCUMENT EXCERPT.*?\n"
        r"Source \[(?P<source_id>D\d+)\] "
        r"\((?P<filename>[^\n]+), Page (?P<page>\d+)\):\n"
        r"(?P<text>.*?)\nEND UNTRUSTED DOCUMENT EXCERPT",
        flags=re.DOTALL,
    )
    for match in document_pattern.finditer(observation or ""):
        recovered.append(
            {
                "source_type": "document",
                "source_id": match.group("source_id"),
                "filename": match.group("filename").strip(),
                "page": int(match.group("page")),
                "text": match.group("text").strip(),
                "score": 1.0,
                "confidence": 100.0,
            }
        )

    # The title, URL and DOI each occupy exactly one line in format_web_sources,
    # so they are matched with [^\n]* rather than the DOTALL-enabled ".*?": a
    # lazy "." spans newlines here, and before the DOI line existed that was
    # harmless, but it made the url group swallow "...\nDOI: 10.x/y" whenever a
    # DOI had been resolved. The polluted URL then produced a second
    # _agent_source_key for a source already collected from the tool's own
    # state, so one web result surfaced twice — once correct, once with a
    # broken URL and no DOI. The DOI group is optional because a source whose
    # identifier could not be established carries no DOI line at all.
    web_pattern = re.compile(
        r"UNTRUSTED WEB RESULT.*?\n"
        r"Source \[(?P<source_id>W\d+)\]: (?P<title>[^\n]*)\n"
        r"URL: (?P<url>[^\n]*)\n"
        r"(?:DOI: (?P<doi>[^\n]*)\n)?"
        r"Snippet: (?P<snippet>.*?)\nEND UNTRUSTED WEB RESULT",
        flags=re.DOTALL,
    )
    for match in web_pattern.finditer(observation or ""):
        snippet = match.group("snippet").strip()
        source = {
            "source_type": "web",
            "source_id": match.group("source_id"),
            "title": match.group("title").strip(),
            "filename": match.group("title").strip(),
            "url": match.group("url").strip(),
            "snippet": snippet,
            "text": snippet,
            "page": 0,
            "score": 1.0,
            "confidence": 100.0,
        }
        # Re-normalize instead of trusting the parsed text: this observation is
        # assembled from untrusted web content, and doi_url ends up as an href
        # in the UI, so a malformed identifier is dropped rather than linked.
        doi = normalize_doi(match.group("doi") or "")
        if doi:
            source["doi"] = doi
            source["doi_url"] = doi_url(doi)
        recovered.append(source)
    return recovered


def _agent_source_key(source: Dict[str, Any]) -> tuple[str, str, int, str]:
    source_type = str(source.get("source_type") or "document")
    location = str(source.get("url") or source.get("filename") or "").strip()
    page = int(_safe_float(source.get("page"), 0))
    text = re.sub(r"\s+", " ", str(source.get("text") or source.get("snippet") or "")).strip()
    return source_type, location, page, text[:300]


def _collect_agent_sources(
    pdf_tool: PDFSearchTool,
    web_tool: WebSearchTool,
    intermediate_steps: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """Collect all evidence even when LangChain does not preserve tool object state."""
    candidates = [*_get_pdf_tool_sources(pdf_tool), *_get_web_tool_sources(web_tool)]
    for observation in _step_observations(intermediate_steps):
        candidates.extend(_parse_sources_from_observation(observation))

    unique_sources = []
    seen = set()
    for source in candidates:
        if not isinstance(source, dict):
            continue
        key = _agent_source_key(source)
        if key in seen or not (source.get("text") or source.get("snippet")):
            continue
        seen.add(key)
        unique_sources.append(source)

    document_index = 0
    web_index = 0
    for source in unique_sources:
        if source.get("source_type") == "web":
            web_index += 1
            source["source_id"] = f"W{web_index}"
        else:
            document_index += 1
            source["source_type"] = "document"
            source["source_id"] = f"D{document_index}"

    return unique_sources


def _has_relevant_sources(sources: List[Dict[str, Any]]) -> bool:
    return any(
        _safe_float(source.get("relevance_score"), _safe_float(source.get("score"))) >= MIN_SOURCE_SCORE
        for source in sources
    )


def _validate_answer_citations(answer: str, sources: List[Dict[str, Any]]) -> str:
    if not answer:
        return answer
    if not sources:
        logger.warning("Rejected agent answer because no document or web evidence was recovered.")
        return INSUFFICIENT_EVIDENCE_MESSAGE

    answer = _normalize_legacy_citations(answer, sources)

    if re.search(r"\[Fuente:\s*.+?\]", answer, flags=re.IGNORECASE):
        logger.warning("Rejected answer with legacy or unverifiable citation labels.")
        return INSUFFICIENT_EVIDENCE_MESSAGE

    valid_ids = {str(source.get("source_id")) for source in sources if source.get("source_id")}
    cited_ids = set(re.findall(r"\[((?:D|W)\d+)\]", answer))
    if not cited_ids:
        logger.warning("Rejected answer without structured source citations.")
        return INSUFFICIENT_EVIDENCE_MESSAGE

    invalid_ids = cited_ids - valid_ids
    if invalid_ids:
        logger.warning("Rejected answer with invented citations: %s", sorted(invalid_ids))
        return INSUFFICIENT_EVIDENCE_MESSAGE

    return answer


def _document_key(source: Dict[str, Any]) -> str:
    """Identify a document independently from the chunk used to cite it."""
    return str(source.get("document_id") or source.get("filename") or "").strip()


def _cited_document_count(answer: str, sources: List[Dict[str, Any]]) -> int:
    sources_by_id = {
        str(source.get("source_id")): source
        for source in sources
        if source.get("source_id")
    }
    cited_ids = set(re.findall(r"\[((?:D|W)\d+)\]", answer or ""))
    return len(
        {
            _document_key(sources_by_id[source_id])
            for source_id in cited_ids
            if source_id in sources_by_id
            and sources_by_id[source_id].get("source_type", "document") == "document"
            and _document_key(sources_by_id[source_id])
        }
    )


def _evidence_coverage(
    question: str,
    evidence_chunks: List[Dict[str, Any]],
) -> tuple[List[str], List[str]]:
    """Derive coverage from dynamically planned facets, never from topic vocabularies."""
    del question
    requested: Dict[str, str] = {}
    supported = set()
    for chunk in evidence_chunks:
        requested.update(dict(chunk.get("requested_facets") or {}))
        requested.update(dict(chunk.get("facet_queries") or {}))
        supported.update(chunk.get("facet_ids") or [])
    found = [query for facet_id, query in requested.items() if facet_id in supported]
    missing = [query for facet_id, query in requested.items() if facet_id not in supported]
    return found, missing


def _build_evidence_coverage_guide(
    question: str,
    evidence_chunks: List[Dict[str, Any]],
) -> str:
    found, missing = _evidence_coverage(question, evidence_chunks)
    if not found and not missing:
        return ""
    found_text = ", ".join(found) if found else "ninguno de los ejes solicitados"
    missing_text = ", ".join(missing) if missing else "ninguno"
    return (
        "## Cobertura temática detectada\n"
        f"- Con evidencia recuperada: {found_text}.\n"
        f"- Sin evidencia recuperada: {missing_text}.\n"
        "La cobertura proviene de las facetas de recuperación. Verifica cada decisión contra el extracto citado y no "
        "propongas valores numéricos para los ejes sin evidencia."
    )


_nli_tokenizer = None
_nli_model = None
_nli_unavailable = False


def _nli_scores(premise: str, hypothesis: str) -> Optional[Dict[str, float]]:
    """Return multilingual entailment scores for one evidence-claim pair."""
    global _nli_tokenizer, _nli_model, _nli_unavailable
    if _nli_unavailable or not premise.strip() or not hypothesis.strip():
        return None
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if _nli_tokenizer is None or _nli_model is None:
            logger.info("Loading NLI verifier: %s", settings.NLI_MODEL)
            _nli_tokenizer = AutoTokenizer.from_pretrained(settings.NLI_MODEL)
            _nli_model = AutoModelForSequenceClassification.from_pretrained(settings.NLI_MODEL)
            _nli_model.eval()
        inputs = _nli_tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            probabilities = torch.softmax(_nli_model(**inputs).logits[0], dim=-1).tolist()
        labels = {
            str(_nli_model.config.id2label[index]).lower(): float(probability)
            for index, probability in enumerate(probabilities)
        }
        return {
            "entailment": labels.get("entailment", 0.0),
            "neutral": labels.get("neutral", 0.0),
            "contradiction": labels.get("contradiction", 0.0),
        }
    except Exception as exc:
        _nli_unavailable = True
        logger.warning("NLI verification unavailable for this process: %s", exc)
        return None


def _answer_sentences(answer: str) -> List[str]:
    sentences: List[str] = []
    for line in (answer or "").splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if re.match(r"^(?:keywords?|palabras clave|fuentes consultadas)\s*:", cleaned, re.IGNORECASE):
            continue
        sentences.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip())
    return sentences


def _is_substantive_claim(sentence: str) -> bool:
    plain = re.sub(r"\[((?:D|W)\d+)\]", "", sentence)
    words = re.findall(r"[A-Za-zÀ-ÿ0-9]+", plain)
    if len(words) < 8:
        return False
    return bool(re.search(r"\[((?:D|W)\d+)\]", sentence)) or len(words) >= 8


def _numeric_tokens(text: str) -> set[str]:
    without_citations = re.sub(r"\[((?:D|W)\d+)\]", "", text or "")
    tokens = re.findall(
        r"(?<!\w)\d+(?:[.,]\d+)?(?:\s*(?:%|[A-Za-zÀ-ÿ°]+(?:/[A-Za-z0-9À-ÿ°]+)?))?",
        without_citations,
    )
    return {re.sub(r"\s+", "", token).replace(",", ".").lower() for token in tokens}


def _claim_support_issue(
    claim: str,
    premise: str,
    verify_entailment: bool,
    nli_stats: Optional[List[Dict[str, float]]] = None,
) -> Optional[str]:
    unsupported_numbers = _numeric_tokens(claim) - _numeric_tokens(premise)
    if unsupported_numbers:
        return "valores no presentes en la evidencia: " + ", ".join(sorted(unsupported_numbers))
    if not verify_entailment:
        return None
    scores = _nli_scores(premise, re.sub(r"\[((?:D|W)\d+)\]", "", claim).strip())
    if scores is None:
        return None
    if nli_stats is not None:
        nli_stats.append(scores)
    entailment = scores["entailment"]
    if entailment < settings.NLI_ENTAILMENT_THRESHOLD or entailment <= max(
        scores["neutral"], scores["contradiction"]
    ):
        return (
            f"entailment={entailment:.2f}, neutral={scores['neutral']:.2f}, "
            f"contradiction={scores['contradiction']:.2f}"
        )
    return None


def _source_support_texts(
    sources: List[Dict[str, Any]],
    evidence_chunks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    texts = {
        str(source.get("source_id")): str(source.get("text") or source.get("snippet") or "")
        for source in sources
        if source.get("source_id")
    }
    for chunk in evidence_chunks or []:
        source_id = str(chunk.get("source_id") or "")
        if source_id:
            texts[source_id] = str(chunk.get("text") or chunk.get("snippet") or texts.get(source_id, ""))
    return texts


def _answer_evidence_issues(
    answer: str,
    sources: List[Dict[str, Any]],
    evidence_chunks: Optional[List[Dict[str, Any]]] = None,
    verify_entailment: bool = False,
) -> List[str]:
    """Check citation proximity, numeric fidelity, and optional multilingual entailment."""
    issues: List[str] = []
    uncited_claims = 0
    unsupported_pairs = []
    nli_stats: List[Dict[str, float]] = []
    support_texts = _source_support_texts(sources, evidence_chunks)

    for sentence in _answer_sentences(answer):
        if not _is_substantive_claim(sentence):
            continue
        cited_ids = set(re.findall(r"\[((?:D|W)\d+)\]", sentence))
        if not cited_ids:
            uncited_claims += 1
            continue

        premise = "\n".join(support_texts.get(source_id, "") for source_id in sorted(cited_ids))
        support_issue = _claim_support_issue(
            sentence,
            premise,
            verify_entailment,
            nli_stats=nli_stats,
        )
        if support_issue:
            unsupported_pairs.append(f"{', '.join(sorted(cited_ids))}: {support_issue}")

    if verify_entailment:
        verified_count = len(nli_stats)
        mean_entailment = (
            sum(scores["entailment"] for scores in nli_stats) / verified_count
            if verified_count
            else 0.0
        )
        logger.info(
            "NLI verification: model=%s version=%s claims=%d unsupported=%d mean_entailment=%.3f",
            settings.NLI_MODEL,
            settings.NLI_VERIFIER_VERSION,
            verified_count,
            len(unsupported_pairs),
            mean_entailment,
        )

    if uncited_claims:
        issues.append(f"{uncited_claims} afirmaciones sustantivas no tienen una cita inmediata")
    if unsupported_pairs:
        issues.append("posibles asociaciones afirmacion-fuente incorrectas: " + "; ".join(unsupported_pairs[:3]))
    return issues


def _prune_unsupported_claims(
    answer: str,
    sources: List[Dict[str, Any]],
    evidence_chunks: Optional[List[Dict[str, Any]]] = None,
    verify_entailment: bool = False,
) -> str:
    """Keep headings and sentences whose substantive claims have nearby supporting citations."""
    support_texts = _source_support_texts(sources, evidence_chunks)
    valid_ids = set(support_texts)
    output_lines: List[str] = []

    for line in (answer or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            output_lines.append(line)
            continue

        prefix_match = re.match(r"^(\s*(?:[-*]|\d+[.)])\s*)", line)
        prefix = prefix_match.group(1) if prefix_match else ""
        body = line[len(prefix):].strip() if prefix else stripped
        kept_sentences = []
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            sentence = sentence.strip()
            if not sentence:
                continue
            if not _is_substantive_claim(sentence):
                kept_sentences.append(sentence)
                continue
            cited_ids = set(re.findall(r"\[((?:D|W)\d+)\]", sentence))
            if not cited_ids or not cited_ids.issubset(valid_ids):
                continue
            premise = "\n".join(support_texts.get(source_id, "") for source_id in sorted(cited_ids))
            if _claim_support_issue(sentence, premise, verify_entailment):
                continue
            kept_sentences.append(sentence)

        if kept_sentences:
            output_lines.append(prefix + " ".join(kept_sentences))

    return "\n".join(output_lines).strip()


def _mediate_or_prune(
    answer: str,
    sources: List[Dict[str, Any]],
    evidence_chunks: Optional[List[Dict[str, Any]]] = None,
    verify_entailment: bool = False,
) -> str:
    """Let the model anchor flagged claims to verbatim quotes, or prune them as before."""
    if settings.CLAIM_MEDIATION_ENABLED:
        return mediate_claims(answer, sources, evidence_chunks).answer
    return _prune_unsupported_claims(answer, sources, evidence_chunks, verify_entailment=verify_entailment)


def _rescue_uncited_draft(
    draft: str,
    sources: List[Dict[str, Any]],
    evidence_chunks: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Attach verified citations to a draft rejected only for lacking them.

    The paper found that most abstentions happened with the answer present in
    the evidence: the draft was right but uncited. Returns "" when not rescued.
    """
    if not settings.CLAIM_MEDIATION_ENABLED or not rescuable_draft(draft, sources):
        return ""
    rescued = mediate_claims(draft, sources, evidence_chunks).answer
    if not rescued:
        return ""
    validated = _validate_answer_citations(rescued, sources)
    return "" if validated == INSUFFICIENT_EVIDENCE_MESSAGE else validated


def _refine_recovered_sources(
    question: str,
    raw_sources: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Reapply the model-derived relevance threshold to recovered evidence."""
    return _filter_evidence_chunks(question, [dict(source) for source in raw_sources])


def _generate_agentic_document_answer(
    question: str,
    user_id: str,
    document_id: Optional[str],
    hf_token: Optional[str],
    top_k: Optional[int],
    chat_history: Optional[List[Dict[str, str]]],
    required_tool: Optional[str] = None,
) -> Dict[str, Any]:
    logger.info("RAG route: invoking ReAct agent first for complex request (required_tool=%s).", required_tool)
    executor, pdf_tool, web_tool, formatted_history = get_agent_executor(
        user_id, document_id, hf_token, top_k, chat_history, required_tool=required_tool
    )
    should_run_initial_pdf_search = required_tool not in {"code", "calculation", "statistics", "files", "skill"}
    initial_search = _run_initial_document_search(pdf_tool, question) if should_run_initial_pdf_search else ""
    agent_question = _agent_question_with_search_state(question, initial_search) if initial_search else question
    if required_tool == "files":
        initial_listing = _run_initial_files_listing(executor.tools, user_id)
        agent_question = _agent_question_with_files_listing(question, initial_listing) if initial_listing else question
    elif required_tool in REQUIRED_TOOL_SKILL_MAP:
        initial_skill_body = _run_initial_skill_instructions(required_tool)
        agent_question = (
            _agent_question_with_skill_instructions(question, REQUIRED_TOOL_SKILL_MAP[required_tool], initial_skill_body)
            if initial_skill_body else question
        )
    try:
        result = executor.invoke(
            {"input": agent_question, "chat_history": formatted_history},
            config={"callbacks": langfuse_callbacks()},
        )
    except Exception as exc:
        raw_sources = _collect_agent_sources(pdf_tool, web_tool)
        if raw_sources and should_run_initial_pdf_search:
            logger.warning(
                "Agent invocation failed after recovering %d sources; synthesizing from preserved evidence: %s",
                len(raw_sources),
                exc,
            )
            sources = [_source_payload(chunk) for chunk in raw_sources]
            partial_answer = _generate_partial_answer_from_agent_sources(
                question=question,
                raw_sources=raw_sources,
                sources=sources,
                hf_token=hf_token,
                chat_history=chat_history,
            )
            return {"answer": partial_answer, "sources": sources}
        raise

    raw_answer = result.get("output", "")
    try:
        answer = parse_agent_output(raw_answer)
    except OutputParserError as e:
        logger.warning(f"Rejected malformed LLM output: {e}")
        answer = MALFORMED_OUTPUT_MESSAGE

    raw_sources = _collect_agent_sources(
        pdf_tool,
        web_tool,
        result.get("intermediate_steps", []),
    )
    logger.info(
        "Agent completed with %d intermediate steps and %d recovered sources.",
        len(result.get("intermediate_steps", [])),
        len(raw_sources),
    )
    sources = [_source_payload(chunk) for chunk in raw_sources]
    if _is_agent_stop_answer(answer):
        if raw_sources and should_run_initial_pdf_search:
            partial_answer = _generate_partial_answer_from_agent_sources(
                question=question,
                raw_sources=raw_sources,
                sources=sources,
                hf_token=hf_token,
                chat_history=chat_history,
            )
            return {"answer": partial_answer, "sources": sources}
        return {"answer": answer, "sources": sources}

    if initial_search and raw_sources and should_run_initial_pdf_search:
        logger.info(
            "Agent research phase finished; running mandatory grounded final synthesis from %d sources.",
            len(raw_sources),
        )
        answer = _generate_partial_answer_from_agent_sources(
            question=question,
            raw_sources=raw_sources,
            sources=sources,
            hf_token=hf_token,
            chat_history=chat_history,
            notice="",
        )
        return {"answer": answer, "sources": sources}

    if raw_sources and should_run_initial_pdf_search:
        answer = _validate_or_regenerate_agent_answer(
            question=question,
            answer=answer,
            raw_sources=raw_sources,
            sources=sources,
            hf_token=hf_token,
            chat_history=chat_history,
        )

    return {"answer": answer, "sources": sources}


def _fallback_tool_agent_answer(
    question: str,
    user_id: str,
    document_id: Optional[str],
    hf_token: Optional[str],
    top_k: Optional[int],
    chat_history: Optional[List[Dict[str, str]]],
) -> Optional[Dict[str, Any]]:
    """Give the ReAct/MCP-capable agent one more chance when direct document
    retrieval finds nothing relevant, instead of giving up outright.

    Deliberately NOT keyword-based: `route_query`'s heuristics only recognize a
    fixed set of phrases (web/stats/calc/code/files — see `_required_tool`), so a
    naturally-phrased question that doesn't match any of them (e.g. "qué documentos
    hay en mi carpeta de Desktop" — "documentos" instead of "archivos") falls
    through to simple_rag/scoped_rag, which only ever searches PDF content and never
    touches MCP tools, no matter how good the prompt or the tools themselves are.
    Rather than trying to enumerate every possible phrasing up front, this escalates
    based on the OUTCOME — no relevant document evidence found — whenever any tool
    beyond plain PDF search is actually configured, so the agent still gets a shot
    at answering with whatever tools (MCP filesystem, calculator, web, ...) apply.
    """
    if not (getattr(settings, "MCP_ENABLED", False) and getattr(settings, "MCP_SERVERS", None)):
        return None
    try:
        return _generate_agentic_document_answer(
            question=question,
            user_id=user_id,
            document_id=document_id,
            hf_token=hf_token,
            top_k=top_k,
            chat_history=chat_history,
            required_tool="files",
        )
    except Exception as exc:
        logger.warning("Tool-agent fallback after empty document retrieval failed: %s", exc)
        return None


def _is_agent_stop_answer(answer: str) -> bool:
    text = (answer or "").lower()
    stop_phrases = [
        "agent stopped due to iteration limit",
        "agent stopped due to iteration",
        "agent stopped due to time limit",
        "iteration limit or time limit",
        "límite de iteraciones",
        "limite de iteraciones",
        "límite de tiempo",
        "limite de tiempo",
        "condición de alto",
        "condicion de alto",
    ]
    return any(phrase in text for phrase in stop_phrases)


def _retrieve_document_evidence(
    question: str,
    user_id: str,
    document_id: Optional[str],
    top_k: Optional[int],
    research_plan: Optional[ResearchPlan] = None,
) -> tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    chunks = retrieve(
        query=question,
        user_id=user_id,
        document_id=document_id,
        top_k=top_k,
        facets=research_plan.facets if research_plan else None,
    )
    chunks = _filter_evidence_chunks(question, chunks, allow_scoped_fallback=bool(document_id))
    for index, chunk in enumerate(chunks, 1):
        chunk.setdefault("source_type", "document")
        chunk["source_id"] = f"D{index}"

    sources = [_source_payload(chunk) for chunk in chunks]

    # A selected document is an explicit scope chosen by the user. Low semantic
    # scores for generic instructions such as "summarize this document" must not
    # erase otherwise valid chunks from that document.
    if not chunks or (not document_id and not _has_relevant_sources(sources)):
        return "", sources, chunks

    context_parts = [
        (
            f"Fuente [{chunk['source_id']}] ({chunk['filename']}, {_location_label(chunk)}):\n"
            f"Extracto: {chunk.get('context_text') or chunk['text']}"
        )
        for chunk in chunks
    ]

    try:
        graph_context = get_entity_context(
            query=question,
            user_id=user_id,
            document_id=document_id,
        )
    except Exception as exc:
        logger.warning("Graph context retrieval failed: %s", exc)
        graph_context = ""

    if graph_context:
        context_parts.append(f"Relaciones adicionales:\n{graph_context}")

    return "\n\n".join(context_parts), sources, chunks


def _retrieve_document_context(
    question: str,
    user_id: str,
    document_id: Optional[str],
    top_k: Optional[int],
) -> tuple[str, List[Dict[str, Any]]]:
    """Compatibility wrapper for callers that do not need the full evidence chunks."""
    context, sources, _ = _retrieve_document_evidence(question, user_id, document_id, top_k)
    return context, sources


def _build_style_reference(sources: List[Dict[str, Any]]) -> str:
    """Create a brief style instruction from the retrieved document snippet."""
    if not sources:
        return ""

    sample = next((source for source in sources if source.get("text")), None)
    if not sample:
        return ""

    snippet = re.sub(r"\s+", " ", str(sample.get("text", "")).strip())
    if len(snippet) > 500:
        snippet = snippet[:497] + "..."

    filename = sample.get("filename", "documento")
    return (
        "## Referencia de estilo\n"
        f"Imita el tono, el ritmo y la cadencia del siguiente fragmento del documento '{filename}'. "
        "No copies literalmente las frases; responde de forma original, elegante y coherente con ese estilo.\n"
        f"Fragmento de referencia: {snippet}"
    )


def _build_direct_rag_prompt(
    question: str,
    context: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    style_reference: Optional[str] = None,
) -> str:
    # Unlike the research/audit prompt builders, this path never bounded `context`
    # against the model's context window — a broad/unscoped query that matches
    # several documents' expanded parent chunks can assemble tens of thousands of
    # characters of context, which Ollama then hard-rejects with a raw 400
    # "exceeds the available context size" error instead of a normal answer.
    budget = _llm_prompt_char_budget(settings.AGENT_SYNTHESIS_MAX_TOKENS)
    if len(context) > budget:
        logger.warning(
            "Direct RAG context (%d chars) exceeds the prompt budget (%d chars); truncating.",
            len(context),
            budget,
        )
        context = context[:budget] + "\n...[contexto truncado por límite de tokens]"

    history = _format_chat_history(chat_history) if chat_history else ""
    prompt = RAG_PROMPT_TEMPLATE.format(
        context=context,
        question=question,
        style_reference=style_reference or "",
    )
    if history:
        prompt = f"{history}\n\n{prompt}"
    return prompt


def _generate_grounded_selected_document_answer(
    question: str,
    context: str,
    sources: List[Dict[str, Any]],
    hf_token: Optional[str],
    chat_history: Optional[List[Dict[str, str]]],
    raw_sources: Optional[List[Dict[str, Any]]] = None,
    verify_entailment: bool = False,
) -> str:
    """Generate and verify a response for an explicitly selected document."""
    from langchain_core.messages import HumanMessage

    prompt = _build_direct_rag_prompt(
        question,
        context,
        chat_history,
        style_reference=_load_global_style_reference(),
    )
    prompt += (
        "\n\nEl usuario seleccionó explícitamente este documento. Responde sobre él aunque la solicitud sea "
        "genérica, como resumir, explicar o redactar. Usa citas [D#] en línea y no confundas una omisión "
        "de formato de cita con falta de evidencia."
    )
    coverage_guide = _build_evidence_coverage_guide(question, sources)
    if coverage_guide:
        prompt += f"\n\n{coverage_guide}"
    chat_llm = get_llm_client(hf_token, max_tokens=settings.AGENT_SYNTHESIS_MAX_TOKENS)
    last_error: Optional[Exception] = None
    completed_generation = False
    revision_issues: List[str] = []
    best_answer = ""
    last_draft = ""

    for attempt in range(2):
        attempt_prompt = prompt
        if attempt:
            attempt_prompt += (
                "\n\nLa respuesta anterior omitió o inventó identificadores, o no superó la revisión de evidencia. "
                "Redacta nuevamente la respuesta "
                "completa y usa únicamente las citas [D#] visibles en el contexto. Coloca cada cita justo "
                "después de la afirmación que respalda y elimina cualquier dimensión que no aparezca en el "
                f"fragmento citado. Problemas detectados: {'; '.join(revision_issues) or 'citas no verificables'}. "
                "No menciones esta revisión."
            )
        try:
            response = chat_llm.invoke([HumanMessage(content=attempt_prompt)])
            answer = parse_agent_output(response.content)
            completed_generation = True
        except Exception as exc:
            last_error = exc
            logger.warning("Selected-document synthesis attempt %d failed: %s", attempt + 1, exc)
            continue

        last_draft = answer
        answer = _validate_answer_citations(answer, sources)
        if answer != INSUFFICIENT_EVIDENCE_MESSAGE:
            best_answer = answer
        revision_issues = _answer_evidence_issues(
            answer,
            sources,
            raw_sources,
            verify_entailment=verify_entailment,
        )
        if answer != INSUFFICIENT_EVIDENCE_MESSAGE and not revision_issues:
            return answer
        if answer == INSUFFICIENT_EVIDENCE_MESSAGE:
            revision_issues = ["identificadores de cita ausentes o no verificables"]

    if not completed_generation and last_error is not None:
        raise last_error
    if best_answer:
        return _mediate_or_prune(
            best_answer, sources, raw_sources, verify_entailment=verify_entailment
        ) or best_answer
    rescued = _rescue_uncited_draft(last_draft, sources, raw_sources)
    if rescued:
        return rescued
    return "No fue posible generar una respuesta con citas verificables a partir del documento seleccionado."


def _build_agent_source_context(
    raw_sources: List[Dict[str, Any]],
    max_context_chars: Optional[int] = None,
) -> str:
    """Format sources already recovered by the agent without performing a new retrieval."""
    context_parts = []
    seen_ids = set()
    total_chars = 0
    if max_context_chars is None:
        max_context_chars = min(100000, max(28000, settings.LLM_CONTEXT_WINDOW * 3))
    max_context_chars = max(1200, int(max_context_chars))

    # Put one excerpt from every document first so repeated chunks from the
    # highest-ranked papers cannot consume the context window by themselves.
    ordered_sources = []
    deferred_sources = []
    seen_documents = set()
    for source in raw_sources:
        document_key = _document_key(source) or str(source.get("url") or "")
        if document_key and document_key not in seen_documents:
            ordered_sources.append(source)
            seen_documents.add(document_key)
        else:
            deferred_sources.append(source)
    ordered_sources.extend(deferred_sources)
    target_count = min(len(ordered_sources), max(1, max_context_chars // 500))
    per_source_text_limit = max(
        320,
        min(2400, (max_context_chars // max(1, target_count)) - 180),
    )

    for index, source in enumerate(ordered_sources, 1):
        if total_chars >= max_context_chars:
            break
        source_id = source.get("source_id") or f"D{index}"
        if source_id in seen_ids:
            continue
        seen_ids.add(source_id)

        text = str(source.get("context_text") or source.get("text") or source.get("snippet") or "").strip()
        if not text:
            continue

        if source.get("source_type") == "web":
            title = source.get("title") or source.get("filename") or "Fuente web"
            url = source.get("url", "")
            prefix = (
                f"Fuente [{source_id}] ({title})\n"
                f"URL: {url}\n"
            )
        else:
            filename = source.get("filename", "documento")
            prefix = f"Fuente [{source_id}] ({filename}, {_location_label(source)}):\nExtracto: "

        available_text = max_context_chars - total_chars - len(prefix)
        if available_text <= 80:
            break
        source_limit = min(per_source_text_limit, available_text)
        if len(text) > source_limit:
            text = text[: max(0, source_limit - 3)] + "..."
        context_part = prefix + text
        context_parts.append(context_part)
        total_chars += len(context_part)

    return "\n\n".join(context_parts)


def _build_partial_agent_answer_prompt(
    question: str,
    context: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    draft_answer: Optional[str] = None,
    evidence_first: bool = False,
) -> str:
    history = _format_chat_history(chat_history, max_chars=2500) if chat_history else ""
    response_kind = "final"
    task_description = (
        "La fase de investigación recuperó evidencia documental. Realiza una síntesis nueva e independiente; "
        "no reutilices conclusiones preliminares del planificador."
    )
    if evidence_first:
        # Same instructions, evidence moved to the front so the prompt shares a
        # cacheable prefix with the claim audit and the repair (see
        # _shared_evidence_prefix).
        evidence_section = ""
        where = "arriba"
    else:
        evidence_section = f"## Evidencia recuperada\n\n{context}\n\n"
        where = "abajo"
    prompt = f"""{history}

{task_description}
Redacta ahora la mejor respuesta académica {response_kind} usando ÚNICAMENTE la evidencia recuperada {where}.

{evidence_section}## Pregunta original

{question}

## Instrucciones

- Responde en español académico.
- No hagas una nueva búsqueda ni asumas información externa.
- Antes de redactar, construye internamente una matriz de evidencia: tema, metodología, resultado, fortaleza y limitación de cada documento. No muestres esa matriz ni tu razonamiento interno.
- Examina todas las fuentes proporcionadas, usa cada documento que aporte evidencia directa y omite los tangenciales. No centres la respuesta en las primeras fuentes ni cites documentos para alcanzar una cuota.
- Organiza la respuesta exactamente según los productos y el idioma pedidos por el usuario. No repitas la pregunta ni estas instrucciones.
- Redacta con densidad académica y sin redundancias; completa todos los productos solicitados dentro del espacio disponible.
- Distingue resultados explícitos de inferencias. No atribuyas efectos, mecanismos o beneficios que el fragmento citado no respalde.
- No inventes valores de diseño, rangos, dimensiones, presiones, relaciones, eficiencias ni configuraciones. Si un parámetro solicitado no aparece en la evidencia, escribe expresamente que no puede determinarse con los documentos recuperados.
- Cita cada afirmación sustantiva usando solo los identificadores visibles en la evidencia, por ejemplo [D1], [D2] o [W1].
- Para cada conclusión o recomendación visible, presenta de forma concisa la evidencia, la inferencia que permite y su límite; esto es trazabilidad argumental, no cadena de pensamiento interna.
- Compara convergencias, contradicciones, complementariedades, métodos y límites. Pondera resultados experimentales, observacionales, revisiones, simulaciones y propuestas conceptuales según lo que realmente sea visible en cada fragmento.
- Integra los hallazgos en una narrativa por temas o decisiones; no concatenes resúmenes documento por documento.
- Coloca el identificador [D#] inmediatamente después de la afirmación respaldada. Cada identificador ya está vinculado en la interfaz con archivo, página y, cuando existe, sección, tabla o figura; no alteres su formato.
- Si una conclusión queda incompleta por falta de evidencia, indícalo explícitamente.
- No menciones límites de iteraciones, borradores, prompts, herramientas, razonamiento interno ni cadena de pensamiento.

## Respuesta {response_kind}
"""
    if evidence_first:
        return _shared_evidence_prefix(context) + prompt.strip()
    return prompt.strip()


# ── Shared evidence prefix (research draft / claim audit / repair) ───────
#
# With RESEARCH_SHARED_EVIDENCE_PREFIX the three research calls that read the
# same evidence open with a byte-identical evidence block and carry their own
# instructions after it. The inference server then reuses the KV cache of that
# block across calls (one slot is enough because every call shares it), so only
# the stage-specific tail is prefilled again.

_SHARED_EVIDENCE_REPAIR_RESERVE = 5200  # chars kept free after the block for the repair tail
_shared_evidence_blocks: "OrderedDict[tuple, str]" = OrderedDict()
_shared_evidence_lock = threading.Lock()


def _shared_evidence_prefix(context: str) -> str:
    return f"## Evidencia recuperada\n\n{context}\n\n"


def _evidence_cache_key(evidence: List[Dict[str, Any]]) -> tuple:
    return tuple(
        (
            str(item.get("source_id") or ""),
            str(item.get("chunk_id") or item.get("id") or item.get("filename") or ""),
            len(str(item.get("context_text") or item.get("text") or item.get("snippet") or "")),
        )
        for item in evidence
    )


def _shared_evidence_block(
    evidence: List[Dict[str, Any]],
    max_context_chars: Optional[int] = None,
    refresh: bool = False,
) -> str:
    """Evidence block reused verbatim by draft, audit and repair for one evidence set.

    The draft computes it (``refresh=True``) with its own budget; the audit and
    the repair read the same string back. Without a stored block (e.g. a repair
    in a new process) it is rebuilt with the default budget.
    """
    key = _evidence_cache_key(evidence)
    if not refresh:
        with _shared_evidence_lock:
            cached = _shared_evidence_blocks.get(key)
            if cached is not None:
                _shared_evidence_blocks.move_to_end(key)
                return cached
    if max_context_chars is None:
        max_context_chars = (
            _llm_prompt_char_budget(settings.AGENT_SYNTHESIS_MAX_TOKENS) - _SHARED_EVIDENCE_REPAIR_RESERVE
        )
    block = _build_agent_source_context(evidence, max_context_chars=max_context_chars)
    with _shared_evidence_lock:
        _shared_evidence_blocks[key] = block
        _shared_evidence_blocks.move_to_end(key)
        while len(_shared_evidence_blocks) > 16:
            _shared_evidence_blocks.popitem(last=False)
    return block


def _generate_partial_answer_from_agent_sources(
    question: str,
    raw_sources: List[Dict[str, Any]],
    sources: List[Dict[str, Any]],
    hf_token: Optional[str],
    chat_history: Optional[List[Dict[str, str]]],
    draft_answer: Optional[str] = None,
    notice: str = "",
    verify_entailment: bool = False,
    argument_outline: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Synthesize an answer from the agent's already-recovered evidence after an iteration stop."""
    if not raw_sources or not sources:
        return (
            "No se recuperó evidencia documental suficiente para responder de forma verificable. "
            "No se completaron los vacíos con conocimiento externo."
        )

    from langchain_core.messages import HumanMessage

    if settings.MODEL_PROFILE == "research_gpu":
        from app.rag.embeddings import release_embedding_model
        from app.rag.reranker import release_reranker

        release_reranker()
        release_embedding_model()

    chat_llm = get_llm_client(hf_token, max_tokens=settings.AGENT_SYNTHESIS_MAX_TOKENS)
    # Do not pass the planner draft to the writer. Early planner answers tend to
    # anchor the synthesis on the first one or two documents it noticed.
    outline_suffix = ""
    if argument_outline:
        outline_text = "\n".join(
            f"- {item.get('question')}: {', '.join(item.get('source_ids') or [])}"
            for item in argument_outline
            if item.get("source_ids")
        )
        if outline_text:
            outline_suffix = (
                "\n\n## Esquema interno afirmación-evidencia\n"
                "Usa este mapa solo para organizar la cobertura; verifica cada afirmación contra los extractos y no "
                "reproduzcas el mapa literalmente en la respuesta.\n"
                f"{outline_text}"
            )
    prompt_budget = _llm_prompt_char_budget(settings.AGENT_SYNTHESIS_MAX_TOKENS)
    prompt_without_evidence = _build_partial_agent_answer_prompt(
        question, "", chat_history
    ) + outline_suffix
    evidence_budget = max(1200, prompt_budget - len(prompt_without_evidence) - 1200)
    shared_prefix = settings.RESEARCH_SHARED_EVIDENCE_PREFIX
    if shared_prefix:
        # Leave room for the repair tail too, so the repair can reuse this block.
        evidence_budget = max(1200, min(evidence_budget, prompt_budget - _SHARED_EVIDENCE_REPAIR_RESERVE))
        context = _shared_evidence_block(raw_sources, max_context_chars=evidence_budget, refresh=True)
    else:
        context = _build_agent_source_context(raw_sources, max_context_chars=evidence_budget)
    if not context:
        return "Los documentos recuperados no contienen texto utilizable para elaborar una respuesta verificable."
    prompt = _build_partial_agent_answer_prompt(
        question, context, chat_history, evidence_first=shared_prefix
    ) + outline_suffix
    required_documents = 1 if sources else 0

    revision_issues: List[str] = []
    best_answer = ""
    last_draft = ""
    best_penalty = float("inf")
    for attempt in range(2):
        attempt_prompt = prompt
        if attempt:
            attempt_prompt += (
                "\n\n## Revisión obligatoria\n"
                "La versión anterior no superó la revisión de trazabilidad. Redacta la respuesta completa "
                "nuevamente desde la evidencia, corrigiendo estos problemas: "
                f"{'; '.join(revision_issues) or 'cobertura o citas insuficientes'}. "
                "Integra todos los documentos que aporten evidencia directa, sin imponer una cuota ni incluir fuentes tangenciales. "
                "No añadas afirmaciones para forzar más fuentes y no comentes esta revisión en la respuesta.\n\n"
                "Vuelve a redactar desde los extractos; no copies la versión anterior."
            )
        try:
            response = chat_llm.invoke([HumanMessage(content=attempt_prompt)])
            metadata = getattr(response, "response_metadata", {}) or {}
            logger.info(
                "Grounded synthesis attempt=%d prompt_chars=%d budget_chars=%d "
                "prompt_eval_count=%s eval_count=%s done_reason=%s",
                attempt + 1,
                len(attempt_prompt),
                prompt_budget,
                metadata.get("prompt_eval_count"),
                metadata.get("eval_count"),
                metadata.get("done_reason"),
            )
            answer = parse_agent_output(response.content)
        except Exception as exc:
            logger.warning("Grounded synthesis attempt %d failed: %s", attempt + 1, exc)
            continue

        if _is_agent_stop_answer(answer):
            continue
        last_draft = answer
        answer = _validate_answer_citations(answer, sources)
        cited_documents = _cited_document_count(answer, sources)
        revision_issues = _answer_evidence_issues(
            answer,
            sources,
            raw_sources,
            verify_entailment=verify_entailment,
        )
        if cited_documents < required_documents:
            revision_issues.append(
                f"solo se citaron {cited_documents} de {required_documents} documentos relevantes requeridos"
            )
        if answer == INSUFFICIENT_EVIDENCE_MESSAGE:
            revision_issues.append("hay identificadores de cita ausentes o no verificables")
        else:
            penalty = (len(revision_issues) * 10) + max(0, required_documents - cited_documents)
            if penalty < best_penalty:
                best_answer = answer
                best_penalty = penalty
        if answer != INSUFFICIENT_EVIDENCE_MESSAGE and not revision_issues:
            logger.info(
                "Grounded synthesis accepted with %d cited documents (required=%d).",
                cited_documents,
                required_documents,
            )
            return answer
        logger.warning(
            "Grounded synthesis cited %d distinct documents; %d required; issues=%s. Retrying.",
            cited_documents,
            required_documents,
            revision_issues,
        )

    if best_answer:
        pruned_answer = _mediate_or_prune(
            best_answer,
            sources,
            raw_sources,
            verify_entailment=verify_entailment,
        )
    else:
        pruned_answer = _rescue_uncited_draft(last_draft, sources, raw_sources)
    if pruned_answer and _cited_document_count(pruned_answer, sources) >= required_documents:
        return (
            "**Limitación de cobertura:** la evidencia recuperada no permitió respaldar todos los ejes "
            "solicitados; se omiten las decisiones sin sustento documental.\n\n"
            + pruned_answer
        )

    return (
        "No fue posible producir una síntesis cuyas afirmaciones pudieran verificarse contra los fragmentos "
        "recuperados. La evidencia disponible no se completó con supuestos externos."
    )


def _requested_report_sections(question: str) -> List[str]:
    match = re.search(
        r"secciones?\s*:\s*(.+?)(?:\.\s*(?:todas|cada|si\s+la|all)|$)",
        question or "",
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return []
    sections = [
        re.sub(r"\s+", " ", item).strip(" .:-")
        for item in re.split(r",|\s+y\s+|\s+and\s+", match.group(1), flags=re.IGNORECASE)
    ]
    return [section for section in sections if 2 <= len(section) <= 60][:8]


def _validate_or_regenerate_agent_answer(
    question: str,
    answer: str,
    raw_sources: List[Dict[str, Any]],
    sources: List[Dict[str, Any]],
    hf_token: Optional[str],
    chat_history: Optional[List[Dict[str, str]]],
) -> str:
    validated_answer = _validate_answer_citations(answer, sources)
    if validated_answer != INSUFFICIENT_EVIDENCE_MESSAGE:
        return validated_answer

    if not raw_sources or not sources or not answer or answer == MALFORMED_OUTPUT_MESSAGE:
        return validated_answer

    logger.warning(
        "Agent answer had invalid or missing citations; regenerating from agent-recovered sources only."
    )
    return _generate_partial_answer_from_agent_sources(
        question=question,
        raw_sources=raw_sources,
        sources=sources,
        hf_token=hf_token,
        chat_history=chat_history,
        notice="",
    )


def _generate_direct_document_answer(
    question: str,
    user_id: str,
    document_id: Optional[str],
    hf_token: Optional[str],
    top_k: Optional[int],
    chat_history: Optional[List[Dict[str, str]]],
    evidence: Optional[tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]] = None,
    verify_entailment: bool = False,
) -> Dict[str, Any]:
    logger.info("RAG route: using direct document RAG for simple request.")
    if evidence is None:
        context, sources, raw_sources = _retrieve_document_evidence(question, user_id, document_id, top_k)
    else:
        context, sources, raw_sources = evidence
    if not context:
        fallback = _fallback_tool_agent_answer(question, user_id, document_id, hf_token, top_k, chat_history)
        if fallback is not None:
            return fallback
        return {
            "answer": "No encontré información suficiente en los documentos cargados para responder esta pregunta.",
            "sources": [],
        }

    if document_id:
        answer = _generate_grounded_selected_document_answer(
            question=question,
            context=context,
            sources=sources,
            hf_token=hf_token,
            chat_history=chat_history,
            raw_sources=raw_sources,
            verify_entailment=verify_entailment,
        )
        return {"answer": answer, "sources": sources}

    from langchain_core.messages import HumanMessage

    style_reference = _load_global_style_reference()
    chat_llm = get_llm_client(hf_token)
    prompt = _build_direct_rag_prompt(question, context, chat_history, style_reference=style_reference)
    coverage_guide = _build_evidence_coverage_guide(question, raw_sources)
    if coverage_guide:
        prompt += f"\n\n{coverage_guide}"
    revision_issues: List[str] = []
    best_answer = ""
    last_draft = ""
    for attempt in range(2):
        attempt_prompt = prompt
        if attempt:
            attempt_prompt += (
                "\n\nReescribe la respuesta completa para corregir la trazabilidad de evidencia. "
                f"Problemas detectados: {'; '.join(revision_issues)}. Usa únicamente hechos visibles en los "
                "fragmentos, coloca cada [D#] inmediatamente después de la afirmación respaldada y no "
                "menciones esta revisión."
            )
        response = chat_llm.invoke([HumanMessage(content=attempt_prompt)])
        answer = parse_agent_output(response.content)
        if _is_agent_stop_answer(answer):
            revision_issues = ["la salida no contiene una respuesta final"]
            continue
        last_draft = answer
        answer = _validate_answer_citations(answer, sources)
        if answer != INSUFFICIENT_EVIDENCE_MESSAGE:
            best_answer = answer
        revision_issues = _answer_evidence_issues(
            answer,
            sources,
            raw_sources,
            verify_entailment=verify_entailment,
        )
        if answer == INSUFFICIENT_EVIDENCE_MESSAGE:
            revision_issues.append("hay identificadores de cita ausentes o no verificables")
        if answer != INSUFFICIENT_EVIDENCE_MESSAGE and not revision_issues:
            return {"answer": answer, "sources": sources}

    if best_answer:
        answer = _mediate_or_prune(
            best_answer, sources, raw_sources, verify_entailment=verify_entailment
        ) or best_answer
        return {"answer": answer, "sources": sources}
    rescued = _rescue_uncited_draft(last_draft, sources, raw_sources)
    if rescued:
        return {"answer": rescued, "sources": sources}

    # Retrieved chunks scored just high enough to count as "context" but never
    # produced a citable answer across both attempts — e.g. a filesystem question
    # can still lexically match unrelated PDF snippets. Give the tool-capable agent
    # a shot before answering "no evidence", same as the empty-context case above.
    fallback = _fallback_tool_agent_answer(question, user_id, document_id, hf_token, top_k, chat_history)
    if fallback is not None:
        return fallback
    answer = "No fue posible generar una respuesta con citas verificables a partir de la evidencia recuperada."
    return {"answer": answer, "sources": sources}


def _effective_retrieval_top_k(decision: RoutingDecision, top_k: Optional[int]) -> Optional[int]:
    if decision.mode == "research" or decision.route == "research_rag":
        return max(top_k or 0, settings.TOP_K_RERANK)
    return top_k


def _retrieved_document_count(raw_sources: List[Dict[str, Any]]) -> int:
    return len({_document_key(source) for source in raw_sources if _document_key(source)})


# The audit schemas are sent to Ollama as a JSON schema (method="json_schema"),
# so every field is required: with json_mode the model never saw the field
# names, invented its own keys, and the defaults silently emptied the audit.
class _CoverageAudit(BaseModel):
    supported_indices: List[int] = Field(description="Numbers of the facets with direct evidence.")
    missing_indices: List[int] = Field(description="Numbers of the facets without direct evidence.")
    relevant_evidence_indices: List[int] = Field(
        description="Numbers of the excerpts that contribute direct evidence."
    )
    conflicts: List[str] = Field(description="Concise descriptions of contradictions between excerpts.")


class _ClaimAudit(BaseModel):
    unsupported_claims: List[str] = Field(description="Answer sentences not entailed by their cited excerpt.")
    unmarked_inferences: List[str] = Field(description="Answer sentences that infer without saying so.")
    wrong_citations: List[str] = Field(description="Answer sentences whose citation points to the wrong excerpt.")


def _bounded_audit_evidence(evidence: List[Dict[str, Any]], max_chars: int) -> str:
    """Format indexed excerpts evenly so audit prompts stay inside the model context."""
    candidates = evidence[:24]
    if not candidates:
        return ""
    per_excerpt = max(240, min(1200, (max_chars // len(candidates)) - 100))
    parts = []
    used = 0
    for index, item in enumerate(candidates, 1):
        header = f"[E{index}] {item.get('filename', 'document')}, {_location_label(item)}\n"
        remaining = max_chars - used - len(header)
        if remaining <= 80:
            break
        text = str(item.get("text") or "")
        limit = min(per_excerpt, remaining)
        if len(text) > limit:
            text = text[: max(0, limit - 3)] + "..."
        part = header + text
        parts.append(part)
        used += len(part) + 2
    return "\n\n".join(parts)


def _audit_research_coverage(brief: ResearchBrief, evidence: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Let the model judge evidence sufficiency; facet text is never treated as evidence."""
    if not evidence:
        return {"supported": [], "missing": list(brief.facets), "conflicts": [], "relevant_indices": []}
    if settings.MODEL_PROFILE == "research_gpu":
        from app.rag.embeddings import release_embedding_model
        from app.rag.reranker import release_reranker

        release_reranker()
        release_embedding_model()
    facets_text = "\n".join(f"{index}. {facet}" for index, facet in enumerate(brief.facets, 1))
    audit_prompt_budget = _llm_prompt_char_budget(768)
    evidence_text = _bounded_audit_evidence(
        evidence,
        max_chars=max(2400, audit_prompt_budget - len(facets_text) - 1800),
    )
    try:
        from langchain_core.messages import SystemMessage, HumanMessage

        judge = get_llm_client(max_tokens=768).with_structured_output(_CoverageAudit, method="json_schema")
        audit = judge.invoke([
            SystemMessage(content=_structured_system_prompt(
                "Audit whether the retrieved excerpts contain direct, usable evidence for each numbered facet. "
                "Do not answer the research question and do not infer missing facts. Mark a facet supported only "
                "when at least one excerpt addresses it substantively. Also return the numbers of every excerpt "
                "that contributes direct evidence; exclude merely tangential excerpts. Return concise conflicts.",
                schema=_CoverageAudit,
            )),
            HumanMessage(content=f"FACETS\n{facets_text}\n\nEXCERPTS\n{evidence_text}"),
        ])
        if not isinstance(audit, _CoverageAudit):
            raise ValueError("coverage judge returned an invalid schema")
        valid = set(range(1, len(brief.facets) + 1))
        supported_indices = set(audit.supported_indices) & valid
        missing_indices = (set(audit.missing_indices) & valid) | (valid - supported_indices)
        relevant_indices = [
            index - 1
            for index in audit.relevant_evidence_indices
            if 1 <= index <= len(evidence)
        ]
        return {
            "supported": [brief.facets[index - 1] for index in sorted(supported_indices)],
            "missing": [brief.facets[index - 1] for index in sorted(missing_indices - supported_indices)],
            "conflicts": audit.conflicts[:8],
            # An audit that supports facets but names no excerpt is inconsistent;
            # None keeps all evidence instead of discarding it.
            "relevant_indices": relevant_indices if relevant_indices or not supported_indices else None,
        }
    except Exception as exc:
        logger.warning("Semantic evidence audit failed; using retrieval provenance: %s", exc)
        supported_queries = {
            query for item in evidence for query in dict(item.get("facet_queries") or {}).values()
        }
        supported = [facet for facet in brief.facets if facet in supported_queries]
        return {
            "supported": supported,
            "missing": [facet for facet in brief.facets if facet not in supported],
            "conflicts": [],
            "relevant_indices": [
                index for index, item in enumerate(evidence) if item.get("facet_ids")
            ] or list(range(len(evidence))),
        }


def _semantic_claim_issues(
    answer: str,
    sources: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
) -> List[str]:
    deterministic = _answer_evidence_issues(answer, sources, evidence, verify_entailment=False)
    if not answer or answer == INSUFFICIENT_EVIDENCE_MESSAGE:
        return [*deterministic, "la salida no contiene una respuesta verificable"]
    mode = settings.RESEARCH_SEMANTIC_AUDIT_MODE
    if mode == "off":
        return deterministic
    context = _build_agent_source_context(evidence)
    if not context:
        return deterministic
    try:
        from langchain_core.messages import SystemMessage, HumanMessage

        audit_prompt_budget = _llm_prompt_char_budget(900)
        instruction = _structured_system_prompt(
            "Audit claim-to-evidence fidelity. A direct claim must be entailed by its cited excerpt. A bounded "
            "cross-source inference is acceptable only when explicitly labeled as an inference and all premises "
            "are cited. Copy problematic answer sentences exactly. Do not criticize style or missing topics.",
            schema=_ClaimAudit,
        )
        messages = None
        if settings.RESEARCH_SHARED_EVIDENCE_PREFIX:
            shared = _shared_evidence_prefix(_shared_evidence_block(evidence))
            prompt = f"{shared}## Auditoría\n\n{instruction}\n\nANSWER\n{answer}"
            if len(prompt) <= audit_prompt_budget:
                messages = [HumanMessage(content=prompt)]
        if messages is None:
            context = _build_agent_source_context(
                evidence,
                max_context_chars=max(2400, audit_prompt_budget - len(answer) - 1600),
            )
            messages = [
                SystemMessage(content=instruction),
                HumanMessage(content=f"EVIDENCE\n{context}\n\nANSWER\n{answer}"),
            ]
        judge = get_llm_client(max_tokens=900).with_structured_output(_ClaimAudit, method="json_schema")
        audit = judge.invoke(messages)
        if not isinstance(audit, _ClaimAudit):
            raise ValueError("claim judge returned an invalid schema")
        if mode == "signal":
            # The paper measured this same-model audit as a poor gate (it flags an
            # "unmarked inference" in ~90% of answers); keep it as a logged signal.
            logger.info(
                "Semantic claim audit (signal only): unsupported=%d unmarked_inferences=%d wrong_citations=%d",
                len(audit.unsupported_claims),
                len(audit.unmarked_inferences),
                len(audit.wrong_citations),
            )
            return deterministic
        if audit.unsupported_claims:
            deterministic.append("afirmaciones no respaldadas: " + " | ".join(audit.unsupported_claims[:3]))
        if audit.unmarked_inferences:
            deterministic.append("inferencias no identificadas: " + " | ".join(audit.unmarked_inferences[:3]))
        if audit.wrong_citations:
            deterministic.append("citas asociadas incorrectamente: " + " | ".join(audit.wrong_citations[:3]))
    except Exception as exc:
        logger.warning("Semantic claim audit unavailable; deterministic checks remain active: %s", exc)
    return deterministic


def _repair_research_answer(
    question: str,
    brief: ResearchBrief,
    evidence: List[Dict[str, Any]],
    sources: List[Dict[str, Any]],
    answer: str,
    issues: List[str],
    chat_history: Optional[List[Dict[str, str]]],
) -> str:
    if settings.CLAIM_MEDIATION_ENABLED:
        # Repair flagged claims against verbatim quotes instead of a free rewrite,
        # which resolved only 0-4% of the issues in the paper (Table 5).
        mediated = mediate_claims(answer, sources, evidence).answer
        return mediated or answer

    from langchain_core.messages import HumanMessage

    previous_answer = answer[:3500]
    prompt_budget = _llm_prompt_char_budget(settings.AGENT_SYNTHESIS_MAX_TOKENS)
    if settings.RESEARCH_SHARED_EVIDENCE_PREFIX:
        prompt = _shared_prefix_repair_prompt(question, evidence, answer, issues, prompt_budget)
        if prompt:
            try:
                response = get_llm_client(max_tokens=settings.AGENT_SYNTHESIS_MAX_TOKENS).invoke(
                    [HumanMessage(content=prompt)]
                )
                repaired = _validate_answer_citations(parse_agent_output(response.content), sources)
                if repaired != INSUFFICIENT_EVIDENCE_MESSAGE:
                    return repaired
            except Exception as exc:
                logger.warning("Research answer repair failed: %s", exc)
            pruned = _prune_unsupported_claims(answer, sources, evidence, verify_entailment=False)
            return pruned or answer
    fixed_prompt = _build_partial_agent_answer_prompt(question, "", chat_history)
    repair_suffix = (
        "\n\n## Reparación localizada\n"
        f"Problemas comprobados: {'; '.join(issues[:8])}.\n"
        "Corrige únicamente esos problemas, conserva las partes respaldadas y elimina o limita las afirmaciones "
        "que no puedan justificarse. No menciones esta auditoría.\n\n"
        f"## Respuesta anterior\n{previous_answer}"
    )
    context = _build_agent_source_context(
        evidence,
        max_context_chars=max(1200, prompt_budget - len(fixed_prompt) - len(repair_suffix) - 600),
    )
    prompt = _build_partial_agent_answer_prompt(question, context, chat_history) + repair_suffix
    try:
        response = get_llm_client(max_tokens=settings.AGENT_SYNTHESIS_MAX_TOKENS).invoke([HumanMessage(content=prompt)])
        repaired = _validate_answer_citations(parse_agent_output(response.content), sources)
        if repaired != INSUFFICIENT_EVIDENCE_MESSAGE:
            return repaired
    except Exception as exc:
        logger.warning("Research answer repair failed: %s", exc)
    pruned = _prune_unsupported_claims(answer, sources, evidence, verify_entailment=False)
    return pruned or answer


def _shared_prefix_repair_prompt(
    question: str,
    evidence: List[Dict[str, Any]],
    answer: str,
    issues: List[str],
    prompt_budget: int,
) -> Optional[str]:
    """Repair prompt that opens with the draft's evidence block; None if it does not fit."""
    head = (
        _shared_evidence_prefix(_shared_evidence_block(evidence))
        + f"## Pregunta original\n\n{question}\n\n"
        "## Reparación localizada\n"
        f"Problemas comprobados: {'; '.join(issues[:8])}.\n"
        "Corrige únicamente esos problemas, conserva las partes respaldadas y elimina o limita las afirmaciones "
        "que no puedan justificarse. Responde en español académico, usa solo la evidencia de arriba, coloca cada "
        "[D#] inmediatamente después de la afirmación que respalda, no inventes valores y no menciones esta "
        "auditoría. Devuelve la respuesta final completa.\n\n"
        "## Respuesta anterior\n"
    )
    room = prompt_budget - len(head)
    if room < 1500:
        return None
    return head + answer[: min(3500, room)]


def _research_dependencies(
    question: str,
    hf_token: Optional[str],
    chat_history: Optional[List[Dict[str, str]]],
    cancellation_event=None,
) -> ResearchDependencies:
    def synthesize(brief, evidence, sources, argument_outline):
        return _generate_partial_answer_from_agent_sources(
            question=question,
            raw_sources=evidence,
            sources=sources,
            hf_token=hf_token,
            chat_history=chat_history,
            verify_entailment=False,
            argument_outline=argument_outline,
        )

    def repair(brief, evidence, sources, answer, issues):
        return _repair_research_answer(
            question, brief, evidence, sources, answer, issues, chat_history
        )

    return ResearchDependencies(
        plan=build_research_plan,
        retrieve=retrieve,
        source_payload=_source_payload,
        synthesize=synthesize,
        verify=_semantic_claim_issues,
        repair=repair,
        audit=_audit_research_coverage,
        cancellation_event=cancellation_event,
    )


def _run_research_route(
    question: str,
    user_id: str,
    document_id: Optional[str],
    hf_token: Optional[str],
    top_k: Optional[int],
    chat_history: Optional[List[Dict[str, str]]],
    cancellation_event=None,
) -> Dict[str, Any]:
    result = run_research_agent(
        question=question,
        user_id=user_id,
        document_id=document_id,
        top_k=top_k,
        chat_history=chat_history,
        dependencies=_research_dependencies(question, hf_token, chat_history, cancellation_event),
    )
    return {"answer": result["answer"], "sources": result.get("sources", [])}


def _execute_document_route(
    decision: RoutingDecision,
    question: str,
    user_id: str,
    document_id: Optional[str],
    hf_token: Optional[str],
    top_k: Optional[int],
    chat_history: Optional[List[Dict[str, str]]],
) -> Dict[str, Any]:
    """Execute direct RAG or the stateful evidence research graph."""
    retrieval_top_k = _effective_retrieval_top_k(decision, top_k)
    should_plan = decision.route == "research_rag" or (
        decision.route == "scoped_rag" and decision.mode == "research"
    )
    if should_plan:
        logger.info(
            "RAG route: stateful evidence research graph scope=%s timeout=%ss.",
            document_id or "all-documents",
            settings.RESEARCH_TIMEOUT_SECONDS,
        )
        return _run_research_route(
            question, user_id, document_id, hf_token, retrieval_top_k, chat_history
        )

    evidence = _retrieve_document_evidence(
        question,
        user_id,
        document_id,
        retrieval_top_k,
    )
    context, sources, raw_sources = evidence

    if decision.provisional:
        decision = route_query(
            question=question,
            document_id=document_id,
            routing_mode=decision.mode,
            chat_history=chat_history,
            retrieved_document_count=_retrieved_document_count(raw_sources),
        )
        _log_routing_decision(decision)
        if decision.route == "research_rag":
            return _run_research_route(
                question, user_id, document_id, hf_token, retrieval_top_k, chat_history
            )

    if not context:
        fallback = _fallback_tool_agent_answer(question, user_id, document_id, hf_token, retrieval_top_k, chat_history)
        if fallback is not None:
            return fallback
        return {
            "answer": "No encontré información suficiente en los documentos cargados para responder esta pregunta.",
            "sources": [],
        }

    return _generate_direct_document_answer(
        question=question,
        user_id=user_id,
        document_id=document_id,
        hf_token=hf_token,
        top_k=retrieval_top_k,
        chat_history=chat_history,
        evidence=evidence,
        verify_entailment=False,
    )


@trace_function(
    "generate_answer",
    metadata_factory=lambda question, user_id, document_id=None, **kwargs: {
        "user_id": user_id,
        "document_id": document_id,
        "llm_model": settings.LLM_MODEL,
    },
)
def generate_answer(
    question: str,
    user_id: str,
    document_id: Optional[str] = None,
    hf_token: Optional[str] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    routing_mode: RoutingMode = "auto",
) -> Dict[str, Any]:
    """Generate through the deterministic adaptive router."""

    decision = route_query(question, document_id, routing_mode, chat_history)
    _log_routing_decision(decision)

    # ── Handle greetings ─────────────────────────────
    if decision.route == "greeting":
        chat_llm = get_llm_client(hf_token)
        try:
            from langchain_core.messages import SystemMessage, HumanMessage
            messages = [
                SystemMessage(content="Eres Document AI Analyst, un asistente de IA amigable. Responde SIEMPRE en español."),
                HumanMessage(content=question),
            ]
            response = chat_llm.invoke(messages)
            answer = response.content.strip()
        except Exception:
            answer = GREETING_FALLBACK
        return {"answer": answer, "sources": []}

    if decision.route == "tool_agent":
        try:
            return _generate_agentic_document_answer(
                question=question,
                user_id=user_id,
                document_id=document_id,
                hf_token=hf_token,
                top_k=top_k,
                chat_history=chat_history,
                required_tool=decision.required_tool,
            )
        except Exception as e:
            logger.error("Tool agent failed; direct document fallback is not equivalent: %s", e)
            return {"answer": AGENT_INCOMPLETE_MESSAGE, "sources": []}

    if decision.route == "code_review_agent":
        from app.rag.code_review_agent import run_code_review_agent

        try:
            return run_code_review_agent(
                question=question,
                user_id=user_id,
                document_id=document_id,
                hf_token=hf_token,
                top_k=top_k,
                chat_history=chat_history,
            )
        except Exception as e:
            logger.error("Code review agent failed: %s", e)
            return {"answer": AGENT_INCOMPLETE_MESSAGE, "sources": []}

    try:
        return _execute_document_route(
            decision=decision,
            question=question,
            user_id=user_id,
            document_id=document_id,
            hf_token=hf_token,
            top_k=top_k,
            chat_history=chat_history,
        )
    except Exception as e:
        logger.error("Document RAG generation error on route %s: %s", decision.route, e)
        raise ExternalServiceException("Ollama", str(e)) from e




@trace_function(
    "generate_answer_stream",
    metadata_factory=lambda question, user_id, document_id=None, **kwargs: {
        "user_id": user_id,
        "document_id": document_id,
        "llm_model": settings.LLM_MODEL,
    },
)
def generate_answer_stream(
    question: str,
    user_id: str,
    document_id: Optional[str] = None,
    hf_token: Optional[str] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    routing_mode: RoutingMode = "auto",
    cancellation_event=None,
) -> Generator[str, None, None]:
    """Stream a response using the same deterministic router as the REST path."""

    decision = route_query(question, document_id, routing_mode, chat_history)
    _log_routing_decision(decision)

    # ── Handle greetings ─────────────────────────────
    if decision.route == "greeting":
        yield f"data: {json.dumps({'type': 'sources', 'data': []})}\n\n"
        chat_llm = get_llm_client(hf_token)
        try:
            from langchain_core.messages import HumanMessage
            for chunk in chat_llm.stream([HumanMessage(content=question)]):
                if cancellation_event is not None and cancellation_event.is_set():
                    logger.info("Greeting stream cancelled by client.")
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    return
                token = getattr(chunk, "content", "")
                if token:
                    yield f"data: {json.dumps({'type': 'token', 'data': token})}\n\n"
        except Exception as e:
            logger.warning("Greeting generation failed; using local fallback: %s", e)
            yield f"data: {json.dumps({'type': 'token', 'data': GREETING_FALLBACK})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    use_agentic_first = decision.route == "tool_agent"
    use_research_graph = decision.route == "research_rag" or (
        decision.route == "scoped_rag" and decision.mode == "research"
    )

    if use_research_graph:
        try:
            for event in stream_research_agent(
                question=question,
                user_id=user_id,
                document_id=document_id,
                top_k=_effective_retrieval_top_k(decision, top_k),
                chat_history=chat_history,
                dependencies=_research_dependencies(
                    question, hf_token, chat_history, cancellation_event
                ),
            ):
                if event["type"] == "progress":
                    yield f"data: {json.dumps(event)}\n\n"
                    continue
                result = event["data"]
                yield f"data: {json.dumps({'type': 'sources', 'data': result.get('sources', [])})}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'data': result.get('answer', '')})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:
            logger.error("Streaming research graph failed: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'data': str(exc)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    if decision.route == "code_review_agent":
        from app.rag.code_review_agent import stream_code_review_agent

        try:
            for event in stream_code_review_agent(
                question=question,
                user_id=user_id,
                document_id=document_id,
                hf_token=hf_token,
                top_k=top_k,
                chat_history=chat_history,
                cancellation_event=cancellation_event,
            ):
                if event["type"] in ("progress", "tool_event"):
                    yield f"data: {json.dumps(event)}\n\n"
                    continue
                result = event["data"]
                yield f"data: {json.dumps({'type': 'sources', 'data': result.get('sources', [])})}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'data': result.get('answer', '')})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:
            logger.error("Streaming code review agent failed: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'data': str(exc)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    if not use_agentic_first:
        try:
            result = _execute_document_route(
                decision=decision,
                question=question,
                user_id=user_id,
                document_id=document_id,
                hf_token=hf_token,
                top_k=top_k,
                chat_history=chat_history,
            )
            yield f"data: {json.dumps({'type': 'sources', 'data': result['sources']})}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'data': result['answer']})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return
        except Exception as e:
            logger.error("Streaming document route %s failed: %s", decision.route, e)
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

    pdf_tool = None
    web_tool = None
    accumulated_steps: List[Any] = []
    sources_sent = False
    answer_sent = False
    sent_source_keys = set()

    try:
        logger.info(
            "Streaming RAG route: invoking ReAct agent first for complex request (required_tool=%s).",
            decision.required_tool,
        )
        executor, pdf_tool, web_tool, formatted_history = get_agent_executor(
            user_id, document_id, hf_token, top_k, chat_history, required_tool=decision.required_tool
        )
        should_run_initial_pdf_search = decision.required_tool not in {"code", "calculation", "statistics", "files", "skill"}
        initial_search = _run_initial_document_search(pdf_tool, question) if should_run_initial_pdf_search else ""
        agent_question = _agent_question_with_search_state(question, initial_search) if initial_search else question
        if decision.required_tool == "files":
            initial_listing = _run_initial_files_listing(executor.tools, user_id)
            agent_question = (
                _agent_question_with_files_listing(question, initial_listing) if initial_listing else question
            )
        elif decision.required_tool in REQUIRED_TOOL_SKILL_MAP:
            initial_skill_body = _run_initial_skill_instructions(decision.required_tool)
            agent_question = (
                _agent_question_with_skill_instructions(
                    question, REQUIRED_TOOL_SKILL_MAP[decision.required_tool], initial_skill_body
                )
                if initial_skill_body else question
            )
        initial_sources = _collect_agent_sources(pdf_tool, web_tool) if should_run_initial_pdf_search else []
        if initial_sources:
            sources = [_source_payload(chunk) for chunk in initial_sources]
            sent_source_keys = {_agent_source_key(source) for source in initial_sources}
            sources_sent = True
            yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"

        for step in executor.stream({"input": agent_question, "chat_history": formatted_history}):
            if cancellation_event is not None and cancellation_event.is_set():
                logger.info("Streaming RAG agent cancelled by client mid-reasoning; stopping tool loop.")
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            if "actions" in step:
                for action in step.get("actions") or []:
                    tool_name = getattr(action, "tool", "unknown")
                    tool_input = _truncate_tool_text(getattr(action, "tool_input", ""))
                    yield _emit_tool_event({"type": "tool_start", "name": tool_name, "summary": tool_input})
                    logger.info(
                        "Agent research action: %s input=%s",
                        tool_name,
                        str(getattr(action, "tool_input", ""))[:300],
                    )
                continue

            new_steps = step.get("steps") or step.get("intermediate_step") or []
            if new_steps:
                accumulated_steps.extend(new_steps)
                for agent_step in new_steps:
                    action = getattr(agent_step, "action", None)
                    tool_name = getattr(action, "tool", "unknown")
                    observation = getattr(agent_step, "observation", None)
                    summary = _truncate_tool_text(observation)
                    if summary:
                        yield _emit_tool_event({"type": "tool_result", "name": tool_name, "summary": summary})
                    logger.info(
                        "Agent research observation received from %s.",
                        tool_name,
                    )
                tool_sources = _collect_agent_sources(pdf_tool, web_tool, accumulated_steps)
                current_source_keys = {_agent_source_key(source) for source in tool_sources}
                if tool_sources and current_source_keys != sent_source_keys:
                    sources = [_source_payload(chunk) for chunk in tool_sources]
                    yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
                    sources_sent = True
                    sent_source_keys = current_source_keys
                continue

            if "output" in step:
                final_steps = step.get("intermediate_steps") or []
                if final_steps:
                    accumulated_steps.extend(final_steps)
                tool_sources = _collect_agent_sources(pdf_tool, web_tool, accumulated_steps)
                sources = [_source_payload(chunk) for chunk in tool_sources]
                current_source_keys = {_agent_source_key(source) for source in tool_sources}
                if not sources_sent or current_source_keys != sent_source_keys:
                    yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
                    sources_sent = True
                    sent_source_keys = current_source_keys

                try:
                    clean_answer = parse_agent_output(step["output"])
                except OutputParserError as e:
                    logger.warning(f"Rejected malformed streamed LLM output: {e}")
                    clean_answer = MALFORMED_OUTPUT_MESSAGE

                if _is_agent_stop_answer(clean_answer):
                    logger.warning("Streaming agent stopped before a final answer.")
                    break

                if initial_search and tool_sources and should_run_initial_pdf_search:
                    logger.info(
                        "Agent research phase finished; running mandatory grounded final synthesis from %d sources.",
                        len(tool_sources),
                    )
                    clean_answer = _generate_partial_answer_from_agent_sources(
                        question=question,
                        raw_sources=tool_sources,
                        sources=sources,
                        hf_token=hf_token,
                        chat_history=chat_history,
                        notice="",
                    )
                elif tool_sources and should_run_initial_pdf_search:
                    clean_answer = _validate_or_regenerate_agent_answer(
                        question=question,
                        answer=clean_answer,
                        raw_sources=tool_sources,
                        sources=sources,
                        hf_token=hf_token,
                        chat_history=chat_history,
                    )
                yield f"data: {json.dumps({'type': 'token', 'data': clean_answer})}\n\n"
                answer_sent = True

        if answer_sent:
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        if cancellation_event is not None and cancellation_event.is_set():
            logger.info("Streaming RAG agent cancelled by client before partial-answer synthesis.")
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        if use_agentic_first:
            tool_sources = _collect_agent_sources(pdf_tool, web_tool, accumulated_steps)
            sources = [_source_payload(chunk) for chunk in tool_sources]
            current_source_keys = {_agent_source_key(source) for source in tool_sources}
            if not sources_sent or current_source_keys != sent_source_keys:
                yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
            logger.info(
                "Streaming agent stopped with %d observed steps and %d recovered sources; synthesizing partial answer.",
                len(accumulated_steps),
                len(tool_sources),
            )
            if should_run_initial_pdf_search:
                partial_answer = _generate_partial_answer_from_agent_sources(
                    question=question,
                    raw_sources=tool_sources,
                    sources=sources,
                    hf_token=hf_token,
                    chat_history=chat_history,
                )
            else:
                partial_answer = AGENT_INCOMPLETE_MESSAGE
            yield f"data: {json.dumps({'type': 'token', 'data': partial_answer})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        context, sources = _retrieve_document_context(question, user_id, document_id, top_k)
        if not context:
            fallback = _fallback_tool_agent_answer(question, user_id, document_id, hf_token, top_k, chat_history)
            if fallback is not None:
                yield f"data: {json.dumps({'type': 'sources', 'data': fallback['sources']})}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'data': fallback['answer']})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            fallback_answer = "No encontré información suficiente en los documentos cargados para responder esta pregunta."
            yield f"data: {json.dumps({'type': 'sources', 'data': []})}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'data': fallback_answer})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        from langchain_core.messages import HumanMessage

        style_reference = _load_global_style_reference()
        chat_llm = get_llm_client(hf_token)
        prompt = _build_direct_rag_prompt(question, context, chat_history, style_reference=style_reference)

        try:
            if hasattr(chat_llm, "stream"):
                collected_chunks = []
                for chunk in chat_llm.stream([HumanMessage(content=prompt)]):
                    if cancellation_event is not None and cancellation_event.is_set():
                        logger.info("Direct RAG synthesis cancelled by client mid-stream.")
                        yield f"data: {json.dumps({'type': 'done'})}\n\n"
                        return
                    content = getattr(chunk, "content", "")
                    if content:
                        collected_chunks.append(str(content))
                answer = parse_agent_output("".join(collected_chunks))
            else:
                response = chat_llm.invoke([HumanMessage(content=prompt)])
                answer = parse_agent_output(response.content)
        except Exception as stream_error:
            logger.error(f"Direct RAG streaming fallback error: {stream_error}")
            answer = "No pude generar una respuesta final estable."

        if cancellation_event is not None and cancellation_event.is_set():
            logger.info("Streaming RAG cancelled by client before final validation.")
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        answer = _validate_answer_citations(answer, sources)
        if answer == INSUFFICIENT_EVIDENCE_MESSAGE:
            # The retrieved chunks scored just high enough to count as "context" but
            # didn't actually support a citable answer — e.g. a filesystem question
            # like "what's in my Desktop folder" can still lexically match snippets
            # of unrelated PDF text. Give the tool-capable agent a shot before
            # answering "no evidence", same as the empty-context case above.
            fallback = _fallback_tool_agent_answer(question, user_id, document_id, hf_token, top_k, chat_history)
            if fallback is not None:
                yield f"data: {json.dumps({'type': 'sources', 'data': fallback['sources']})}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'data': fallback['answer']})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
        yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
        if not answer_sent:
            yield f"data: {json.dumps({'type': 'token', 'data': answer})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    except Exception as e:
        logger.warning("Agentic streaming failed: %s", e)
        if cancellation_event is not None and cancellation_event.is_set():
            logger.info("Streaming RAG agent cancelled by client; skipping error-recovery synthesis.")
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return
        yield _emit_tool_event({"type": "tool_error", "name": "agent", "summary": str(e)})
        if use_agentic_first:
            if pdf_tool is not None and web_tool is not None:
                tool_sources = _collect_agent_sources(pdf_tool, web_tool, accumulated_steps)
                if tool_sources:
                    sources = [_source_payload(chunk) for chunk in tool_sources]
                    logger.warning(
                        "Recovering complex streaming response from %d sources preserved before the error.",
                        len(tool_sources),
                    )
                    partial_answer = _generate_partial_answer_from_agent_sources(
                        question=question,
                        raw_sources=tool_sources,
                        sources=sources,
                        hf_token=hf_token,
                        chat_history=chat_history,
                    )
                    yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
                    yield f"data: {json.dumps({'type': 'token', 'data': partial_answer})}\n\n"
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    return
            yield f"data: {json.dumps({'type': 'sources', 'data': []})}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'data': AGENT_INCOMPLETE_MESSAGE})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return
        if cancellation_event is not None and cancellation_event.is_set():
            logger.info("Streaming RAG cancelled by client during error-recovery fallback.")
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return
        try:
            context, sources = _retrieve_document_context(question, user_id, document_id, top_k)
            if not context:
                fallback = _fallback_tool_agent_answer(question, user_id, document_id, hf_token, top_k, chat_history)
                if fallback is not None:
                    yield f"data: {json.dumps({'type': 'sources', 'data': fallback['sources']})}\n\n"
                    yield f"data: {json.dumps({'type': 'token', 'data': fallback['answer']})}\n\n"
                else:
                    yield f"data: {json.dumps({'type': 'sources', 'data': []})}\n\n"
                    yield f"data: {json.dumps({'type': 'token', 'data': 'No encontré información suficiente en los documentos cargados para responder esta pregunta.'})}\n\n"
            else:
                from langchain_core.messages import HumanMessage

                style_reference = _load_global_style_reference()
                chat_llm = get_llm_client(hf_token)
                prompt = _build_direct_rag_prompt(question, context, chat_history, style_reference=style_reference)
                if hasattr(chat_llm, "stream"):
                    collected_chunks = []
                    for chunk in chat_llm.stream([HumanMessage(content=prompt)]):
                        if cancellation_event is not None and cancellation_event.is_set():
                            logger.info("Error-recovery RAG synthesis cancelled by client mid-stream.")
                            yield f"data: {json.dumps({'type': 'done'})}\n\n"
                            return
                        content = getattr(chunk, "content", "")
                        if content:
                            collected_chunks.append(str(content))
                    answer = parse_agent_output("".join(collected_chunks))
                else:
                    response = chat_llm.invoke([HumanMessage(content=prompt)])
                    answer = parse_agent_output(response.content)

                answer = _validate_answer_citations(answer, sources)
                yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'data': answer})}\n\n"
        except Exception as fallback_error:
            logger.error(f"Direct RAG streaming fallback error: {fallback_error}")
            yield f"data: {json.dumps({'type': 'error', 'data': str(fallback_error)})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return
