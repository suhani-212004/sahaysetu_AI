"""Policy ingestion entry point.

Usage from backend/:
    python -m app.rag.ingest --ingest     # ingest into Qdrant
    python -m app.rag.ingest --dry-run    # preview chunks only

This is now a thin wrapper that delegates to knowledge_base.py.
"""

from app.rag.knowledge_base import main

if __name__ == "__main__":
    raise SystemExit(main())
