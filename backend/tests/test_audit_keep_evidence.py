"""RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY: an audit that names no excerpt keeps the evidence."""
from unittest.mock import MagicMock

import pytest

from app.rag import agent as agent_module
from app.rag.retriever import ResearchBrief

BRIEF = ResearchBrief(main_question="¿Qué medida recomiendan?", facets=["¿Qué medida?", "¿Por qué?"])
EVIDENCE = [
    {"source_id": f"D{i}", "filename": f"study-{i}.pdf", "page": i, "text": f"Texto del estudio {i}."}
    for i in range(1, 4)
]


def _judge(supported, relevant, monkeypatch):
    audit = agent_module._CoverageAudit(
        supported_indices=supported,
        missing_indices=[i for i in (1, 2) if i not in supported],
        relevant_evidence_indices=relevant,
        conflicts=[],
    )
    judge = MagicMock()
    judge.invoke.return_value = audit
    llm = MagicMock()
    llm.with_structured_output.return_value = judge
    monkeypatch.setattr(agent_module, "get_llm_client", MagicMock(return_value=llm))


def test_default_audit_with_nothing_covered_discards_all_evidence(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY", False)
    _judge([], [], monkeypatch)
    result = agent_module._audit_research_coverage(BRIEF, EVIDENCE)
    assert result["relevant_indices"] == []
    assert result["supported"] == []


def test_switch_keeps_all_evidence_when_audit_names_no_excerpt(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY", True)
    _judge([], [], monkeypatch)
    result = agent_module._audit_research_coverage(BRIEF, EVIDENCE)
    assert result["relevant_indices"] is None  # audit_node keeps every item
    assert result["missing"] == list(BRIEF.facets)  # coverage verdict unchanged: more rounds still allowed


@pytest.mark.parametrize("keep", [False, True])
def test_named_excerpts_are_still_filtered(keep, monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY", keep)
    _judge([1], [2], monkeypatch)
    assert agent_module._audit_research_coverage(BRIEF, EVIDENCE)["relevant_indices"] == [1]
