"""Single construction point for chat models (Ollama or an OpenAI-compatible server).

Call sites pass Ollama-style options (``num_ctx``, ``num_predict``, ``reasoning``,
``client_kwargs``...). With ``LLM_BACKEND=ollama`` they reach ``ChatOllama``
unchanged. With ``LLM_BACKEND=openai`` they are translated for ``ChatOpenAI``
against ``LLM_BASE_URL`` (llama.cpp ``llama-server``, vLLM, LM Studio...), which
is how speculative decoding and other server-side options Ollama does not
expose become available. See docs/LLAMA_SERVER.md.

The classes are looked up at call time so tests and the paper instrumentation
can patch ``langchain_ollama.ChatOllama`` / ``langchain_openai.ChatOpenAI``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)


def create_chat_model(**kwargs: Any):
    """Return a LangChain chat model for the configured backend."""
    settings = get_settings()
    if settings.LLM_BACKEND == "openai":
        import langchain_openai

        return langchain_openai.ChatOpenAI(**_openai_kwargs(kwargs))
    import langchain_ollama

    return langchain_ollama.ChatOllama(**kwargs)


def _openai_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    settings = get_settings()
    client_kwargs = dict(kwargs.get("client_kwargs") or {})
    out: Dict[str, Any] = {
        # llama-server serves a single model and ignores the name; vLLM needs the
        # served name, which LLM_OPENAI_MODEL overrides for every call site.
        "model": settings.LLM_OPENAI_MODEL or kwargs.get("model") or settings.LLM_MODEL,
        "base_url": settings.LLM_BASE_URL,
        "api_key": settings.LLM_API_KEY or "sk-no-key-required",
        "temperature": kwargs.get("temperature", 0),
        "max_retries": 1,
    }
    if kwargs.get("num_predict"):
        out["max_tokens"] = kwargs["num_predict"]
    if client_kwargs.get("timeout"):
        out["timeout"] = client_kwargs["timeout"]
    if kwargs.get("callbacks"):
        out["callbacks"] = kwargs["callbacks"]
    if kwargs.get("reasoning") is False:
        # Qwen3 chat templates read this; servers without it ignore the field.
        out["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    # num_ctx and keep_alive are server-side settings there (-c, model residency).
    return out


def llm_usage(response: Any) -> Dict[str, Optional[Any]]:
    """Prompt/completion tokens and stop reason from either backend's response."""
    metadata = dict(getattr(response, "response_metadata", None) or {})
    usage = dict(getattr(response, "usage_metadata", None) or {})
    token_usage = dict(metadata.get("token_usage") or {})
    return {
        "prompt_tokens": metadata.get("prompt_eval_count")
        or usage.get("input_tokens")
        or token_usage.get("prompt_tokens"),
        "completion_tokens": metadata.get("eval_count")
        or usage.get("output_tokens")
        or token_usage.get("completion_tokens"),
        "finish_reason": metadata.get("done_reason") or metadata.get("finish_reason"),
    }
