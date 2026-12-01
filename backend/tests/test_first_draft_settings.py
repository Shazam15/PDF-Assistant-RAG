"""EVIDENCE_NUMBER_NORMALIZATION and DIRECT_RAG_MAX_ATTEMPTS."""
from unittest.mock import MagicMock

import pytest

from app.rag import agent as agent_module

SOURCES = [
    {
        "source_id": "D1",
        "filename": "canal.pdf",
        "page": 3,
        "text": "The expanded canal opened in June 2016 with a third set of locks and 1,200 workers.",
    }
]


@pytest.mark.parametrize(
    "claim",
    [
        "La ampliación del canal abrió en junio de 2016 con un tercer juego de esclusas [D1].",
        "La ampliación del canal empleó a 1.200 trabajadores durante la obra según el informe [D1].",
    ],
)
def test_normalized_numbers_accept_correct_values(monkeypatch, claim):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_NUMBER_NORMALIZATION", True)
    assert agent_module._answer_evidence_issues(claim, SOURCES) == []


def test_paper_numeric_check_is_the_default(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_NUMBER_NORMALIZATION", False)
    claim = "La ampliación del canal abrió en junio de 2016 con un tercer juego de esclusas [D1]."
    assert any("2016con" in issue for issue in agent_module._answer_evidence_issues(claim, SOURCES))


def test_normalized_numbers_still_reject_invented_values(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_NUMBER_NORMALIZATION", True)
    claim = "La ampliación del canal abrió en junio de 2018 con un tercer juego de esclusas [D1]."
    issues = agent_module._answer_evidence_issues(claim, SOURCES)
    assert any("valores no presentes" in issue and "2018" in issue for issue in issues)


def _direct_answer(monkeypatch, attempts, responses):
    monkeypatch.setattr(agent_module.settings, "DIRECT_RAG_MAX_ATTEMPTS", attempts)
    monkeypatch.setattr(agent_module.settings, "CLAIM_MEDIATION_ENABLED", False)
    llm = MagicMock()
    llm.invoke.side_effect = [MagicMock(content=text) for text in responses]
    monkeypatch.setattr(agent_module, "get_llm_client", MagicMock(return_value=llm))
    monkeypatch.setattr(agent_module, "_load_global_style_reference", lambda: "")
    context = "Fuente [D1] (canal.pdf, p. 3):\nExtracto: " + SOURCES[0]["text"]
    result = agent_module._generate_direct_document_answer(
        "¿Cuándo abrió el canal ampliado?", "user", None, None, None, None,
        evidence=(context, SOURCES, SOURCES),
    )
    return result, llm


FLAGGED = (
    "El canal ampliado abrió en junio de 2016 con un tercer juego de esclusas [D1]. "
    "Esta obra transformó por completo el comercio marítimo de toda la región sin ninguna duda."
)


def test_single_attempt_skips_the_rewrite_and_prunes(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_NUMBER_NORMALIZATION", True)
    result, llm = _direct_answer(monkeypatch, 1, [FLAGGED])

    assert llm.invoke.call_count == 1
    assert "2016" in result["answer"]
    assert "transformó por completo" not in result["answer"]


def test_two_attempts_remain_the_default_behaviour(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_NUMBER_NORMALIZATION", True)
    clean = "El canal ampliado abrió en junio de 2016 con un tercer juego de esclusas [D1]."
    result, llm = _direct_answer(monkeypatch, 2, [FLAGGED, clean])

    assert llm.invoke.call_count == 2
    assert result["answer"] == clean
