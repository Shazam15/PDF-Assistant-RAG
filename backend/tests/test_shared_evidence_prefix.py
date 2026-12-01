"""RESEARCH_SHARED_EVIDENCE_PREFIX: draft, claim audit and repair share a cacheable prefix."""
from unittest.mock import MagicMock

import pytest


from app.rag import agent as agent_module

EVIDENCE = [
    {
        "source_id": f"D{index}",
        "filename": f"study-{index}.pdf",
        "document_id": f"doc-{index}",
        "page": index,
        "text": f"Verified evidence from study {index}. " * 120,
    }
    for index in range(1, 9)
]
ANSWER = "Los estudios convergen en el hallazgo principal [D1]. El segundo estudio lo matiza [D2]."


def _common_prefix(a: str, b: str) -> int:
    length = 0
    for x, y in zip(a, b):
        if x != y:
            break
        length += 1
    return length


@pytest.fixture
def shared(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_SHARED_EVIDENCE_PREFIX", True)
    monkeypatch.setattr(agent_module.settings, "LLM_CONTEXT_WINDOW", 8192)
    monkeypatch.setattr(agent_module.settings, "AGENT_SYNTHESIS_MAX_TOKENS", 2048)
    monkeypatch.setattr(agent_module.settings, "CLAIM_MEDIATION_ENABLED", False)
    monkeypatch.setattr(agent_module.settings, "RESEARCH_SEMANTIC_AUDIT_MODE", "gate")
    agent_module._shared_evidence_blocks.clear()
    yield
    agent_module._shared_evidence_blocks.clear()


def _run_draft_audit_repair(monkeypatch):
    evidence = [dict(item) for item in EVIDENCE]
    sources = [dict(item) for item in evidence]
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=ANSWER, response_metadata={})
    structured = MagicMock()
    structured.invoke.return_value = agent_module._ClaimAudit(
        unsupported_claims=[], unmarked_inferences=[], wrong_citations=[]
    )
    llm.with_structured_output.return_value = structured
    monkeypatch.setattr(agent_module, "get_llm_client", MagicMock(return_value=llm))

    agent_module._generate_partial_answer_from_agent_sources(
        question="Compara la evidencia.", raw_sources=evidence, sources=sources,
        hf_token=None, chat_history=None,
    )
    draft_prompt = llm.invoke.call_args_list[0].args[0][0].content
    agent_module._semantic_claim_issues(ANSWER, sources, evidence)
    audit_messages = structured.invoke.call_args.args[0]
    agent_module._repair_research_answer(
        "Compara la evidencia.", None, evidence, sources, ANSWER, ["1 afirmaciones sin cita"], None
    )
    repair_prompt = llm.invoke.call_args_list[-1].args[0][0].content
    return draft_prompt, audit_messages, repair_prompt


def test_draft_audit_and_repair_share_the_evidence_block(shared, monkeypatch):
    draft, audit_messages, repair = _run_draft_audit_repair(monkeypatch)

    assert len(audit_messages) == 1, "the audit must not open with a different system message"
    audit = audit_messages[0].content
    block = agent_module._shared_evidence_prefix(agent_module._shared_evidence_block(EVIDENCE))
    for prompt in (draft, audit, repair):
        assert prompt.startswith(block)
    assert _common_prefix(draft, audit) >= len(block)
    assert _common_prefix(draft, repair) >= len(block)
    assert "[D1]" in block and "[D8]" in block


def test_shared_prompts_stay_within_budget(shared, monkeypatch):
    draft, audit_messages, repair = _run_draft_audit_repair(monkeypatch)

    assert len(draft) <= agent_module._llm_prompt_char_budget(2048)
    assert len(repair) <= agent_module._llm_prompt_char_budget(2048)
    assert len(audit_messages[0].content) <= agent_module._llm_prompt_char_budget(900)


def test_default_layout_is_unchanged(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_SHARED_EVIDENCE_PREFIX", False)
    prompt = agent_module._build_partial_agent_answer_prompt("¿Pregunta?", "Fuente [D1] (a.pdf): texto")

    assert not prompt.startswith("## Evidencia recuperada")
    assert prompt.index("## Evidencia recuperada") < prompt.index("## Pregunta original")
    assert "evidencia recuperada abajo" in prompt
