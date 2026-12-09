"""Audit switches: keep all evidence, or only the most central excerpts, when the audit names none."""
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
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY", 0)
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY", False)
    _judge([], [], monkeypatch)
    result = agent_module._audit_research_coverage(BRIEF, EVIDENCE)
    assert result["relevant_indices"] == []
    assert result["supported"] == []


def test_switch_keeps_all_evidence_when_audit_names_no_excerpt(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY", 0)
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


CENTRAL = [
    {"source_id": "D1", "filename": "a.pdf", "page": 1, "text": "a", "score": 1.0, "facet_scores": {"F1": 1.0}},
    {"source_id": "D2", "filename": "b.pdf", "page": 2, "text": "b", "score": 1.0,
     "facet_scores": {"F1": 0.5, "F2": 1.0, "F3": 1.0}},
    {"source_id": "D3", "filename": "c.pdf", "page": 3, "text": "c", "score": 0.5, "facet_scores": {"F2": 0.5}},
    {"source_id": "D4", "filename": "d.pdf", "page": 4, "text": "d", "score": 1.0,
     "facet_scores": {"F2": 1.0, "F3": 0.5}},
]


def test_central_indices_rank_by_summed_facet_relevance_and_keep_order():
    # D2 (2.5) and D4 (1.5) beat D1 (1.0) despite the tie on score; output keeps source order.
    assert agent_module._central_evidence_indices(CENTRAL, 2) == [1, 3]
    assert agent_module._central_evidence_indices(CENTRAL, 3) == [0, 1, 3]
    assert agent_module._central_evidence_indices(CENTRAL, 10) == [0, 1, 2, 3]


def test_keep_top_switch_keeps_only_central_excerpts(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY", 2)
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY", True)  # top-N wins
    _judge([], [], monkeypatch)
    result = agent_module._audit_research_coverage(BRIEF, CENTRAL)
    assert result["relevant_indices"] == [1, 3]
    assert result["missing"] == list(BRIEF.facets)


def test_keep_top_switch_does_not_touch_named_or_inconsistent_audits(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY", 2)
    _judge([1], [3], monkeypatch)
    assert agent_module._audit_research_coverage(BRIEF, CENTRAL)["relevant_indices"] == [2]
    _judge([1], [], monkeypatch)  # supports a facet but names no excerpt: keeps everything, as before
    assert agent_module._audit_research_coverage(BRIEF, CENTRAL)["relevant_indices"] is None
