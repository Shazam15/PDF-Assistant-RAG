"""Batched reranking across facets, fp16 option and the HTTP backend."""
from unittest.mock import MagicMock

import httpx
import pytest

from app.rag import reranker as reranker_module
from app.rag import retriever
from app.rag.reranker import Reranker


def test_rerank_many_scores_all_requests_in_one_predict_call(monkeypatch):
    model = MagicMock()
    model.predict.return_value = [0.1, 0.9, 2.0, -1.0, 0.5]
    reranker = Reranker(model_name="test")
    monkeypatch.setattr(reranker, "_load_model", lambda: model)

    first = [{"text": "a"}, {"text": "b"}]
    second = [{"text": "c"}, {"text": "d"}, {"text": "e"}]
    ranked = reranker.rerank_many([("q1", first, 2), ("q2", second, 2)])

    assert model.predict.call_count == 1
    assert [doc["text"] for doc in ranked[0]] == ["b", "a"]
    assert [doc["text"] for doc in ranked[1]] == ["c", "e"]
    assert ranked[1][0]["rerank_score"] == 2.0 and ranked[1][0]["relevance_score"] == 1.0


def test_single_rerank_matches_batched_result(monkeypatch):
    model = MagicMock()
    model.predict.side_effect = lambda pairs, **_: [float(len(p[1])) for p in pairs]
    reranker = Reranker(model_name="test")
    monkeypatch.setattr(reranker, "_load_model", lambda: model)
    docs = [{"text": "xx"}, {"text": "xxxx"}, {"text": "x"}]

    single = reranker.rerank("q", [dict(d) for d in docs], top_k=3)
    batched = reranker.rerank_many([("q", [dict(d) for d in docs], 3)])[0]

    assert single == batched


def test_retrieve_reranks_every_facet_once(monkeypatch):
    calls = []

    class BatchReranker:
        def rerank_many(self, requests):
            calls.append([query for query, _, _ in requests])
            out = []
            for _, documents, top_k in requests:
                for rank, doc in enumerate(documents, 1):
                    doc["relevance_score"] = 1.0 / rank
                out.append(documents[:top_k])
            return out

    monkeypatch.setattr(retriever, "get_reranker", lambda: BatchReranker())
    monkeypatch.setattr(retriever, "embed_query", lambda query: f"embedding:{query}")
    monkeypatch.setattr(retriever, "query_document_profiles", lambda **kwargs: None)
    monkeypatch.setattr(
        retriever, "query_chunks",
        lambda query_embedding, user_id, document_id=None, top_k=10, **kw: [
            {"id": query_embedding, "text": query_embedding, "filename": "a.pdf", "page": 1, "score": 0.5}
        ],
    )
    monkeypatch.setattr(retriever, "query_lexical_chunks", lambda **kwargs: [])

    chunks = retriever.retrieve("main", "user", facets=["taxes", "healthcare"])

    assert calls == [["taxes", "healthcare"]]
    assert {c["id"] for c in chunks} == {"embedding:taxes", "embedding:healthcare"}


def test_fp16_is_opt_in(monkeypatch):
    cross_encoder = MagicMock()
    monkeypatch.setattr(reranker_module, "CrossEncoder", cross_encoder)
    monkeypatch.setattr(reranker_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(Reranker, "_safe_max_length", staticmethod(lambda name, value: value), raising=False)

    monkeypatch.setattr(reranker_module.get_settings(), "RERANKER_DTYPE", "float32")
    Reranker(model_name="test", device="cuda")._load_model()
    assert "model_kwargs" not in cross_encoder.call_args.kwargs

    monkeypatch.setattr(reranker_module.get_settings(), "RERANKER_DTYPE", "auto")
    Reranker(model_name="test", device="cuda")._load_model()
    assert cross_encoder.call_args.kwargs["model_kwargs"] == {"torch_dtype": reranker_module.torch.float16}


@pytest.mark.parametrize(
    "payload",
    [
        {"results": [{"index": 1, "relevance_score": 3.0}, {"index": 0, "relevance_score": -1.0}]},
        [{"index": 1, "score": 3.0}, {"index": 0, "score": -1.0}],
    ],
)
def test_http_backend_accepts_jina_and_tei_shapes(monkeypatch, payload):
    settings = reranker_module.get_settings()
    monkeypatch.setattr(settings, "RERANKER_BACKEND", "http")
    monkeypatch.setattr(settings, "RERANKER_HTTP_SCORES", "logit")
    sent = {}

    def handler(request):
        import json
        sent.update(json.loads(request.content))
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(reranker_module, "_http_session", httpx.Client(transport=httpx.MockTransport(handler)))
    reranker = Reranker(model_name="test")
    monkeypatch.setattr(reranker, "_load_model", MagicMock(side_effect=AssertionError("no local model")))

    ranked = reranker.rerank("q", [{"text": "first"}, {"text": "second"}], top_k=2)

    assert [doc["text"] for doc in ranked] == ["second", "first"]
    assert sent["query"] == "q" and sent["documents"] == ["first", "second"] and sent["raw_scores"] is True


def test_http_probabilities_are_mapped_back_to_logits(monkeypatch):
    settings = reranker_module.get_settings()
    monkeypatch.setattr(settings, "RERANKER_BACKEND", "http")
    monkeypatch.setattr(settings, "RERANKER_HTTP_SCORES", "probability")
    payload = {"results": [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.880797}]}
    monkeypatch.setattr(
        reranker_module, "_http_session",
        httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))),
    )

    ranked = Reranker(model_name="test").rerank("q", [{"text": "a"}, {"text": "b"}], top_k=2)

    assert ranked[0]["text"] == "b"
    assert ranked[0]["rerank_score"] == pytest.approx(2.0, abs=1e-4)
    assert ranked[1]["rerank_score"] == pytest.approx(0.0, abs=1e-6)
