"""Standalone unit tests for the RAG module (backend/app/rag/*).

Runs cleanly on its own with only Modules 1 & 2 plus backend/app/rag/
(e.g. `pytest tests/test_rag.py --noconftest -v`). Uses zero live Qdrant
Cloud calls and zero HuggingFace model downloads.
"""

from __future__ import annotations
import qdrant_client.models

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from app import config
from app.rag import get_retriever_with_meta
from app.rag.base import StubRetriever
from app.rag.document_loader import load_all_documents, parse_frontmatter
from app.rag.evaluation import (
    evaluate_retriever,
    f1_score,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from app.rag.knowledge_base import QdrantRetriever, ingest_to_qdrant
from app.rag.semantic_chunker import SemanticChunker, slugify


class _DummyEmbeddingModel:
    """Fast deterministic embedding stub for chunker unit tests."""

    def encode(self, texts, normalize_embeddings=True, **_kw):
        vecs = []
        for idx, _ in enumerate(texts):
            v = np.zeros(4, dtype=np.float32)
            v[idx % 4] = 1.0
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)


def test_parse_frontmatter_and_loader_skips_inactive_and_guides(tmp_path: Path):
    meta, body = parse_frontmatter(
        '---\ndoc_id: fee_2026\ncategory: Fees\nversion: "2026.1"\n'
        'effective_to: null\nis_active: false # superseded\n---\n# Old Fees\nBody.'
    )
    assert meta["doc_id"] == "fee_2026"
    assert meta["version"] == "2026.1"
    assert meta["effective_to"] is None
    assert meta["is_active"] is False
    assert body.strip().startswith("# Old Fees")

    (tmp_path / "README.md").write_text("# Guide\nIgnore me.", encoding="utf-8")
    (tmp_path / "_draft.md").write_text("# Draft\nIgnore me.", encoding="utf-8")
    (tmp_path / "old_policy.md").write_text(
        "---\ncategory: Fees\nis_active: false\n---\n# Old\nSuperseded.", encoding="utf-8"
    )
    (tmp_path / "fees_policy.md").write_text(
        "---\ncategory: Fees\nis_active: true\n---\n# Fees\nPay online.", encoding="utf-8"
    )

    docs = load_all_documents(tmp_path)
    assert [d["filename"] for d in docs] == ["fees_policy.md"]
    assert docs[0]["is_active"] is True


def test_semantic_chunker_bounds_and_slugs():
    md = (
        "# Sample Policy\n\n*Mock disclaimer.*\n\n"
        "## Payment Status\n"
        + ("Bank transactions reconcile automatically within 48 hours. " * 18)
        + "\n\n### Late Fee\nA prescribed late fee applies after the due date.\n"
    )
    chunker = SemanticChunker(min_chunk_size=100, max_chunk_size=400, model=_DummyEmbeddingModel())
    chunks = chunker.chunk_sections(md)
    assert len(chunks) >= 2
    assert all(len(c["text"]) <= 400 for c in chunks)
    assert slugify("Payment Status — Late Fee") == "payment-status-late-fee"

    with pytest.raises(ValueError):
        SemanticChunker(min_chunk_size=500, max_chunk_size=200, model=_DummyEmbeddingModel())


def test_stub_retriever_exact_category_match():
    retriever = StubRetriever()
    res = retriever.retrieve("Fees", "pending payment receipt", k=2)
    assert len(res) == 1
    assert res[0][0] == "Fee Payment Policy"

    # Unknown category with unrelated query does not accidentally substring-match
    res2 = retriever.retrieve("UnknownCategory", "zzzzqqqq", k=1)
    assert res2 == []

    # Shared keyword across policies respects k upper bound
    res3 = retriever.retrieve("Certificate", "portal application submitted", k=2)
    assert len(res3) == 2 and res3[0][0] == "Bonafide Policy"


def test_get_retriever_with_meta_flags_qdrant_outage(monkeypatch):
    monkeypatch.setattr(config.settings, "RAG_PROVIDER", "stub")
    r, fb, err = get_retriever_with_meta()
    assert isinstance(r, StubRetriever) and fb is False and err is None

    monkeypatch.setattr(config.settings, "RAG_PROVIDER", "qdrant")
    monkeypatch.setattr(config.settings, "QDRANT_URL", "")
    r2, fb2, err2 = get_retriever_with_meta()
    assert isinstance(r2, StubRetriever) and fb2 is True and "QDRANT_URL" in (err2 or "")


def test_ingest_embeds_before_deleting_existing_collection(monkeypatch):
    deleted: list[str] = []

    class _FakeQdrantClient:
        def __init__(self, **_kw):
            pass

        def delete_collection(self, name):
            deleted.append(name)

    fake_models = types.SimpleNamespace(
        Distance=types.SimpleNamespace(COSINE="cosine"),
        PayloadSchemaType=types.SimpleNamespace(KEYWORD="keyword", BOOL="bool"),
        PointStruct=lambda **kw: kw,
        VectorParams=lambda **kw: kw,
    )
    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=_FakeQdrantClient))
    monkeypatch.setitem(sys.modules, "qdrant_client.models", fake_models)
    monkeypatch.setattr(
        "app.rag.knowledge_base.embed_texts",
        lambda _texts: (_ for _ in ()).throw(RuntimeError("embedding crash")),
    )

    with pytest.raises(RuntimeError, match="embedding crash"):
        ingest_to_qdrant(
            [{"chunk_id": "c1", "text": "policy text", "source": "a.md#s", "category": "Fees", "metadata": {}}]
        )
    assert deleted == [], "Existing Qdrant collection must NOT be deleted when embedding fails!"

    with pytest.raises(ValueError, match="empty chunk list"):
        ingest_to_qdrant([])
    assert deleted == []


def test_qdrant_retriever_uses_query_points_and_keeps_active_filter(monkeypatch):
    calls: list[dict] = []

    class _FakeQdrantClient:
        def __init__(self, **_kw):
            pass

        def query_points(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                points=[
                    types.SimpleNamespace(
                        payload={"source": "fees_policy.md#payment-status-issues", "text": "48 hours"},
                        score=0.88,
                    )
                ]
            )

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=_FakeQdrantClient))
    monkeypatch.setattr(config.settings, "QDRANT_URL", "https://fake.qdrant.local:6333")
    monkeypatch.setattr(config.settings, "QDRANT_API_KEY", "fake-key")
    monkeypatch.setattr("app.rag.knowledge_base.embed_single", lambda _q: [0.1] * 384)

    retriever = QdrantRetriever(collection_name="test_col")
    out = retriever.retrieve("Fees", "payment pending", k=2, score_threshold=0.4)
    assert out == [("fees_policy.md#payment-status-issues", "48 hours")]
    assert calls[0]["score_threshold"] == 0.4
    must = calls[0]["query_filter"].model_dump(exclude_none=True)["must"]
    assert {"key": "is_active", "match": {"value": True}} in must

    # Non-index error must NOT drop is_active filter or swallow outage
    class _BrokenClient:
        def __init__(self, **_kw):
            pass

        def query_points(self, **_kwargs):
            raise RuntimeError("403 Forbidden")

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=_BrokenClient))
    broken = QdrantRetriever(collection_name="test_col")
    with pytest.raises(RuntimeError, match="403 Forbidden"):
        broken.retrieve("Fees", "payment pending", k=2)


def test_qdrant_empty_category_fallback_still_filters_is_active(monkeypatch):
    calls: list[dict] = []

    class _FallbackClient:
        def __init__(self, **_kw):
            pass

        def query_points(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return types.SimpleNamespace(points=[])
            return types.SimpleNamespace(
                points=[types.SimpleNamespace(payload={"source": "general_policy.md#x", "text": "ok"}, score=0.5)]
            )

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=_FallbackClient))
    monkeypatch.setattr(config.settings, "QDRANT_URL", "https://fake.qdrant.local:6333")
    monkeypatch.setattr("app.rag.knowledge_base.embed_single", lambda _q: [0.1] * 384)

    out = QdrantRetriever().retrieve("Fees", "rare query", k=1)
    assert len(calls) == 2
    assert {"key": "is_active", "match": {"value": True}} in calls[1]["query_filter"].model_dump(exclude_none=True)["must"]
    assert out == [("general_policy.md#x", "ok")]


def test_evaluation_metrics_and_abstention():
    retrieved = ["a", "b", "c"]
    relevant = ["b", "d"]
    assert precision_at_k(retrieved, relevant) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant) == pytest.approx(0.5)
    assert f1_score(1 / 3, 0.5) == pytest.approx(0.4)
    assert mean_reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, 3) < 1.0

    class _MiniRetriever:
        def retrieve(self, category, query, k=3):
            if "swimming" in query:
                return []
            return [("fees_policy.md#a", "txt"), ("fees_policy.md#b", "txt")]

    gt = [
        {"query": "fee issue", "category": "Fees", "relevant_sources": ["fees_policy.md#a"]},
        {"query": "swimming pool", "category": "General", "relevant_sources": []},
    ]
    res = evaluate_retriever(_MiniRetriever(), gt, k=2)
    assert res["recall_at_k"] == 1.0
    assert res["mrr"] == 1.0
    assert res["answerable_queries"] == 1 and res["abstention_queries"] == 1
    assert res["per_query_results"][1]["precision"] == 1.0
    # Ensure JSON serialization succeeds cleanly
    assert json.loads(json.dumps(res))["total_queries"] == 2
