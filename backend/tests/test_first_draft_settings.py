"""EVIDENCE_NUMBER_NORMALIZATION, DIRECT_RAG_MAX_ATTEMPTS, EVIDENCE_CHECK_PARENT_TEXT and EVIDENCE_ROBUST_SENTENCE_SPLIT."""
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


# The model writes from context_text (the parent passage); the child chunk can
# lack values the parent shows, as the year in the citation header of q014.
PARENT_CHUNKS = [
    {
        "source_id": "D1",
        "filename": "sismo.pdf",
        "page": 1,
        "text": "SINAPROC reported damage to 24 residences; accelerations exceeded 150 cm/s2.",
        "context_text": (
            "Earthquake in Santo Domingo on 8 July 2024. "
            "SINAPROC reported damage to 24 residences; accelerations exceeded 150 cm/s2."
        ),
    }
]
PARENT_CLAIM = "SINAPROC reportó daños en 24 residencias tras el sismo del 8 de julio de 2024 [D1]."


@pytest.mark.parametrize("use_parent, flagged", [(False, True), (True, False)])
def test_evidence_check_parent_text(monkeypatch, use_parent, flagged):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_NUMBER_NORMALIZATION", True)
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_CHECK_PARENT_TEXT", use_parent)
    issues = agent_module._answer_evidence_issues(PARENT_CLAIM, PARENT_CHUNKS, PARENT_CHUNKS)
    assert any("2024" in issue for issue in issues) is flagged


ABBREVIATED = (
    "La medida es fumigar los vehículos en puestos de control de la red vial [D1]. "
    "Los mosquitos *Ae. albopictus* viajan de forma pasiva dentro de autos y camiones [D1]."
)
QUOTED = 'Benítez escribe: "el interés fue nulo durante dos siglos. Luego reapareció con fuerza" [D1].'


def test_paper_sentence_split_is_the_default(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_ROBUST_SENTENCE_SPLIT", False)
    assert "albopictus* viajan de forma pasiva dentro de autos y camiones [D1]." in (
        agent_module._split_sentences(ABBREVIATED)
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        (ABBREVIATED, 2),
        (QUOTED, 1),
        ("Según Pinzón et al. hubo daños [D1]. Ver Fig. 2 para el mapa. ¿Qué más? Nada.", 4),
        ('Una comilla suelta " aquí. Otra frase normal [D1].', 2),
        ("El valor fue 0.881 en el modelo [D1]. Siguiente frase.", 2),
    ],
)
def test_robust_sentence_split(monkeypatch, text, expected):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_ROBUST_SENTENCE_SPLIT", True)
    assert len(agent_module._split_sentences(text)) == expected


def test_robust_split_keeps_abbreviated_sentence_whole_when_pruning(monkeypatch):
    monkeypatch.setattr(agent_module.settings, "EVIDENCE_ROBUST_SENTENCE_SPLIT", True)
    sources = [{
        "source_id": "D1", "filename": "aedes.pdf", "page": 2,
        "text": "Vehicles at checkpoints should be fumigated; Ae. albopictus travels passively in cars and trucks.",
    }]
    pruned = agent_module._prune_unsupported_claims(ABBREVIATED, sources, sources)
    assert "*Ae. albopictus* viajan" in pruned
    assert not any(line.lstrip().startswith("albopictus") for line in pruned.splitlines())
