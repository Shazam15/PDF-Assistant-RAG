"""LLM_BACKEND switch: Ollama by default, OpenAI-compatible server on demand."""
import json
from types import SimpleNamespace

import httpx
import langchain_ollama
import langchain_openai
import pytest
from pydantic import BaseModel

from app.rag import llm_client


@pytest.fixture
def settings(monkeypatch):
    s = llm_client.get_settings()
    monkeypatch.setattr(s, "LLM_BASE_URL", "http://gpu-box:8080/v1")
    monkeypatch.setattr(s, "LLM_API_KEY", "")
    monkeypatch.setattr(s, "LLM_OPENAI_MODEL", "")
    return s


def test_ollama_backend_passes_kwargs_through(monkeypatch, settings):
    monkeypatch.setattr(settings, "LLM_BACKEND", "ollama")
    captured = {}
    monkeypatch.setattr(langchain_ollama, "ChatOllama", lambda **kw: captured.update(kw) or "ollama")

    model = llm_client.create_chat_model(model="m", temperature=0, num_ctx=8192, num_predict=10, reasoning=False)

    assert model == "ollama"
    assert captured == {"model": "m", "temperature": 0, "num_ctx": 8192, "num_predict": 10, "reasoning": False}


def test_openai_backend_translates_options(monkeypatch, settings):
    monkeypatch.setattr(settings, "LLM_BACKEND", "openai")

    model = llm_client.create_chat_model(
        model="qwen3:4b", temperature=0, num_ctx=8192, num_predict=700, reasoning=False,
        client_kwargs={"timeout": 90}, keep_alive=0,
    )

    assert isinstance(model, langchain_openai.ChatOpenAI)
    assert model.max_tokens == 700
    assert model.model_name == "qwen3:4b"
    assert str(model.openai_api_base).startswith("http://gpu-box:8080/v1")
    assert model.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_openai_model_override(monkeypatch, settings):
    monkeypatch.setattr(settings, "LLM_BACKEND", "openai")
    monkeypatch.setattr(settings, "LLM_OPENAI_MODEL", "served-name")
    assert llm_client.create_chat_model(model="qwen3:4b").model_name == "served-name"


class Verdict(BaseModel):
    supported: list[int]


def test_openai_backend_structured_output_round_trip(monkeypatch, settings):
    """json_schema structured output works against an OpenAI-shaped server response."""
    monkeypatch.setattr(settings, "LLM_BACKEND", "openai")
    seen = {}

    def handler(request):
        body = json.loads(request.content)
        seen["response_format"] = body.get("response_format")
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "{\"supported\": [1, 3]}"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        })

    model = llm_client.create_chat_model(model="m", temperature=0)
    model.http_client = httpx.Client(transport=httpx.MockTransport(handler))
    model.client = None
    model.root_client = None
    model.validate_environment()

    result = model.with_structured_output(Verdict, method="json_schema").invoke("audit")

    assert result == Verdict(supported=[1, 3])
    assert seen["response_format"]["type"] == "json_schema"


def test_llm_usage_reads_both_backends():
    ollama = SimpleNamespace(
        response_metadata={"prompt_eval_count": 100, "eval_count": 20, "done_reason": "stop"}, usage_metadata=None
    )
    openai = SimpleNamespace(
        response_metadata={"finish_reason": "length", "token_usage": {"prompt_tokens": 50}},
        usage_metadata={"input_tokens": 50, "output_tokens": 7},
    )
    assert llm_client.llm_usage(ollama) == {"prompt_tokens": 100, "completion_tokens": 20, "finish_reason": "stop"}
    assert llm_client.llm_usage(openai) == {"prompt_tokens": 50, "completion_tokens": 7, "finish_reason": "length"}
