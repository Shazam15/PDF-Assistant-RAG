"""Multilingual reranking with raw, model-relative scores."""

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

from sentence_transformers import CrossEncoder
import torch
from torch import nn

from app.config import get_settings

logger = logging.getLogger(__name__)

# ── Reranker Class ─────────────────────────────────────
class Reranker:
    """Reranks documents using a cross-encoder model (BGE reranker)."""

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize the reranker model.

        Args:
            model_name: HuggingFace model ID (defaults to settings.RERANKER_MODEL).
            device: 'cpu', 'cuda', or None (auto-detect).
        """
        settings = get_settings()
        self.model_name = model_name or settings.RERANKER_MODEL
        self.device = device
        self._model: Optional[CrossEncoder] = None

    @staticmethod
    def _safe_max_length(model_name: str, configured_max_length: int) -> int:
        """Clamp RERANK_MAX_LENGTH to what the model's position embeddings actually
        support. CrossEncoder's `max_length` only controls tokenizer truncation — it
        is never validated against the model's own `max_position_embeddings`, so a
        too-large value (e.g. the 2048 default, sized for Qwen3-Reranker) silently
        tokenizes sequences the model itself cannot index, crashing deep inside the
        forward pass with `IndexError: index N is out of bounds for dimension 1 with
        size N` instead of a clear error at load time.
        """
        try:
            from transformers import AutoConfig

            model_config = AutoConfig.from_pretrained(model_name)
            max_position_embeddings = getattr(model_config, "max_position_embeddings", None)
            if isinstance(max_position_embeddings, int) and max_position_embeddings > 0:
                # A small safety margin covers architectures (e.g. XLM-RoBERTa) that
                # reserve a couple of leading position ids for padding/offset, so the
                # true usable length is a few tokens below max_position_embeddings.
                safe_limit = max(16, max_position_embeddings - 8)
                if configured_max_length > safe_limit:
                    logger.warning(
                        "RERANK_MAX_LENGTH=%d exceeds what %s supports (max_position_embeddings=%d); "
                        "clamping to %d.",
                        configured_max_length,
                        model_name,
                        max_position_embeddings,
                        safe_limit,
                    )
                    return safe_limit
        except Exception as exc:
            logger.warning("Could not introspect max_position_embeddings for %s: %s", model_name, exc)
        return configured_max_length

    # Lazy-load the model when needed to avoid long startup times
    def _load_model(self) -> CrossEncoder:
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            logger.info(f"Loading reranker: {self.model_name}")
            requested_device = self.device or get_settings().RERANKER_DEVICE
            device = requested_device
            if requested_device.startswith("cuda") and not torch.cuda.is_available():
                device = "cpu"
                logger.warning(
                    "CUDA was requested for the reranker but is unavailable; falling back to CPU."
                )
            kwargs = {
                "max_length": self._safe_max_length(self.model_name, get_settings().RERANK_MAX_LENGTH),
                "device": device,
            }
            dtype = _resolve_dtype(get_settings().RERANKER_DTYPE, device)
            if dtype is not None:
                kwargs["model_kwargs"] = {"torch_dtype": dtype}
            if "qwen3-reranker" in self.model_name.lower():
                kwargs.update({
                    "prompts": {
                        "research": (
                            "Given a research question, determine whether the document passage provides direct "
                            "evidence that helps answer the query"
                        )
                    },
                    "default_prompt_name": "research",
                })
            self._model = CrossEncoder(self.model_name, **kwargs)
            logger.info("Reranker loaded successfully")
        return self._model

    @staticmethod
    def _passage(document: Dict[str, Any], text_key: str) -> str:
        # Repeat neutral document/section context for the cross-encoder while
        # retaining the literal child text separately for citation checks.
        labels = [document.get("filename"), document.get("section") or document.get("section_title")]
        return "\n".join([str(label) for label in labels if label] + [str(document[text_key])])

    def _score(self, requests: List[Tuple[str, List[str]]]) -> List[List[float]]:
        """Raw, query-relative scores for several (query, passages) requests.

        Local models score every pair in one ``predict`` call, so the facets of a
        research question share batches instead of paying one call each.
        """
        settings = get_settings()
        if settings.RERANKER_BACKEND == "http":
            return [_http_scores(query, passages, self.model_name) for query, passages in requests]
        pairs = [(query, passage) for query, passages in requests for passage in passages]
        if not pairs:
            return [[] for _ in requests]
        # Request raw logits explicitly. CrossEncoder otherwise applies its own
        # sigmoid for single-label models, which would calibrate the score twice.
        flat = list(self._load_model().predict(
            pairs, activation_fn=nn.Identity(), batch_size=settings.RERANK_BATCH_SIZE
        ))
        scores, offset = [], 0
        for _, passages in requests:
            scores.append([float(value) for value in flat[offset:offset + len(passages)]])
            offset += len(passages)
        return scores

    @staticmethod
    def _rank(scores: List[float], documents: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        # Raw logits are only comparable inside this query. They are deliberately
        # not converted to probabilities or compared with a global threshold.
        scored = sorted(zip(scores, range(len(documents)), documents), key=lambda x: x[0], reverse=True)
        reranked = [doc for _, _, doc in scored[:top_k]]
        for rank, (score, _, doc) in enumerate(scored[:top_k], 1):
            doc["rerank_score"] = float(score)
            doc["rerank_rank"] = rank
            doc["relevance_score"] = 1.0 / rank
        return reranked

    # Reranking method that takes a query and a list of documents, and returns them sorted by relevance
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
        text_key: str = "text",
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents based on relevance to the query.

        Args:
            query: The user query.
            documents: List of document dicts (must contain text_key field).
            top_k: Number of top documents to return after reranking.
            text_key: Key in document dict that holds the text content.

        Returns:
            List of reranked documents (same dicts, but sorted by relevance).
        """
        if not documents:
            return []
        return self.rerank_many([(query, documents, top_k)], text_key=text_key)[0]

    def rerank_many(
        self,
        requests: List[Tuple[str, List[Dict[str, Any]], int]],
        text_key: str = "text",
    ) -> List[List[Dict[str, Any]]]:
        """Rerank several (query, documents, top_k) requests with shared batches."""
        passages = [(query, [self._passage(doc, text_key) for doc in documents]) for query, documents, _ in requests]
        scores = self._score(passages)
        return [
            self._rank(request_scores, documents, top_k) if documents else []
            for request_scores, (_, documents, top_k) in zip(scores, requests)
        ]


def _resolve_dtype(name: str, device: str):
    """torch dtype for the reranker weights; None keeps the model default (float32)."""
    name = str(name or "float32").lower()
    if name == "auto":
        return torch.float16 if str(device).startswith("cuda") else None
    if name in {"float16", "fp16", "half"}:
        return torch.float16
    if name in {"bfloat16", "bf16"}:
        return torch.bfloat16
    return None


_http_session = None


def _http_scores(query: str, passages: List[str], model_name: str) -> List[float]:
    """Raw scores from a remote /rerank endpoint (llama.cpp server, TEI or Infinity).

    Sends the Jina/Cohere request shape and accepts both response shapes:
    ``{"results": [{"index", "relevance_score"}]}`` and ``[{"index", "score"}]``.
    Selection works on raw logits (score gaps within one query, like the local
    path). llama-server returns sigmoid probabilities in [0, 1], which are
    mapped back to logits; set RERANKER_HTTP_SCORES=logit for servers that
    already return raw scores (TEI honours ``raw_scores``).
    """
    global _http_session
    import httpx

    settings = get_settings()
    if not passages:
        return []
    if _http_session is None:
        _http_session = httpx.Client()
    response = _http_session.post(
        settings.RERANKER_URL,
        json={
            "model": settings.RERANKER_HTTP_MODEL or model_name,
            "query": query,
            "documents": passages,
            "texts": passages,
            "top_n": len(passages),
            "raw_scores": True,
            "return_documents": False,
            "return_text": False,
        },
        timeout=settings.RERANKER_HTTP_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results", payload) if isinstance(payload, dict) else payload
    scores = [float("-inf")] * len(passages)
    for item in results:
        value = item.get("relevance_score", item.get("score"))
        index = int(item["index"])
        if 0 <= index < len(passages) and value is not None:
            scores[index] = float(value)
    if settings.RERANKER_HTTP_SCORES == "probability":
        scores = [_logit(value) for value in scores]
    return scores


def _logit(probability: float) -> float:
    if probability == float("-inf"):
        return probability
    clamped = min(max(probability, 1e-6), 1.0 - 1e-6)
    return math.log(clamped / (1.0 - clamped))


# Singleton instance for global reuse
_reranker_instance: Optional[Reranker] = None

# Function to get the global reranker instance
def get_reranker(model_name: Optional[str] = None) -> Reranker:
    """Get or create the global reranker instance."""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = Reranker(model_name=model_name)
    return _reranker_instance


def release_reranker() -> None:
    global _reranker_instance
    if _reranker_instance is not None:
        _reranker_instance._model = None
    _reranker_instance = None
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
