import langchain_ollama
import pytest

from app.rag import summarizer


def test_keep_alive_defaults_to_server(monkeypatch):
    monkeypatch.setattr(summarizer.settings, "LLM_KEEP_ALIVE", "")
    assert summarizer._keep_alive_kwargs() == {}


@pytest.mark.parametrize("raw, expected", [("0", 0), ("-1", -1), ("30m", "30m")])
def test_keep_alive_numeric_and_duration(monkeypatch, raw, expected):
    monkeypatch.setattr(summarizer.settings, "LLM_KEEP_ALIVE", raw)
    assert summarizer._keep_alive_kwargs() == {"keep_alive": expected}


@pytest.mark.parametrize("raw, expected", [("", None), ("0", 0)])
def test_summary_client_uses_configured_keep_alive(monkeypatch, raw, expected):
    captured = {}

    class FakeChat:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, messages):
            class Response:
                content = "Resumen."
            return Response()

    monkeypatch.setattr(langchain_ollama, "ChatOllama", FakeChat)
    monkeypatch.setattr(summarizer.settings, "LLM_KEEP_ALIVE", raw)
    assert summarizer.generate_document_summary_from_chunks([{"text": "Texto de prueba."}]) == "Resumen."
    assert captured.get("keep_alive") == expected
