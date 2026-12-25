"""RAG retriever factory.

RAG_PROVIDER=qdrant  -> QdrantRetriever (sentence-transformers + Qdrant)
RAG_PROVIDER=stub    -> StubRetriever   (built-in snippets, offline baseline)

When RAG_PROVIDER=qdrant is configured and Qdrant fails to initialize, this
factory logs a warning and returns (StubRetriever, True, error_message) so
callers can flag the inquiry for human review instead of silently trusting
offline stub snippets.
"""

from __future__ import annotations

import logging

from app.config import settings

logger = logging.getLogger("collegeflow.rag")


def get_retriever_with_meta():
    """Return (retriever, fallback_used, fallback_error)."""
    if settings.RAG_PROVIDER == "qdrant":
        try:
            from app.rag.knowledge_base import QdrantRetriever

            return QdrantRetriever(), False, None
        except Exception as exc:
            logger.warning("Qdrant retriever unavailable (%s); falling back to StubRetriever", exc)
            from app.rag.base import StubRetriever

            return StubRetriever(), True, str(exc)
    from app.rag.base import StubRetriever

    return StubRetriever(), False, None


def get_retriever():
    retriever, _fallback_used, _err = get_retriever_with_meta()
    return retriever
