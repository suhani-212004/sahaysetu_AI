"""Production RAG knowledge base with Qdrant vector store.

Architecture:
1. Document loading (PDF/TXT/MD, YAML front-matter stripped, README/inactive skipped)
2. Markdown-aware semantic chunking (bounded 100..800 chars with section slugs)
3. Embedding (all-MiniLM-L6-v2, 384 dims)
4. Vector store (Qdrant Cloud or in-memory) with category + is_active payload indexes
5. Retrieval (cosine similarity + category/is_active filter + keyword reranking)

CLI:
    python -m app.rag.knowledge_base --preview
    python -m app.rag.knowledge_base --ingest
    python -m app.rag.knowledge_base --query "fee payment pending" --category Fees
    python -m app.rag.knowledge_base --eval
"""

from __future__ import annotations

import json

from app.config import settings
from app.rag.document_loader import load_all_documents
from app.rag.semantic_chunker import SemanticChunker

# ── Embedding ────────────────────────────────────────────────────────────────

_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_EMBEDDING_DIM = 384
_model_cache = None


def get_embedding_model():
    """Lazy-load sentence-transformers model (singleton) to keep startup light."""
    global _model_cache
    if _model_cache is None:
        from sentence_transformers import SentenceTransformer

        _model_cache = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    return _model_cache


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts."""
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return [vec.tolist() for vec in vectors]


def embed_single(text: str) -> list[float]:
    """Embed one query text."""
    model = get_embedding_model()
    vec = model.encode([text], normalize_embeddings=True)
    return vec[0].tolist()


# ── Ingestion pipeline ───────────────────────────────────────────────────────

def build_chunks_from_documents(
    docs: list[dict],
    chunking_strategy: str = "sliding",
    threshold: float = 0.75,
    min_chunk_size: int = 100,
    max_chunk_size: int = 800,
) -> list[dict]:
    """Load documents -> Markdown-aware semantic chunking -> chunk records."""
    chunker = SemanticChunker(
        strategy=chunking_strategy,
        threshold=threshold,
        min_chunk_size=min_chunk_size,
        max_chunk_size=max_chunk_size,
    )

    all_chunks = []
    for doc in docs:
        sec_chunks = chunker.chunk_sections(doc["full_text"])
        for i, item in enumerate(sec_chunks):
            chunk_text = item["text"]
            section = item["section"]
            section_slug = item["section_slug"]
            page = 1
            if doc["format"] == "pdf" and doc.get("pages"):
                chunk_start = chunk_text[:50]
                for p in doc["pages"]:
                    if chunk_start in p["text"]:
                        page = p["page"]
                        break
                source = f"{doc['filename']}#p{page}"
            else:
                source = f"{doc['filename']}#{section_slug}"

            all_chunks.append({
                "chunk_id": f"{doc['filename']}#chunk{i}",
                "text": chunk_text,
                "source": source,
                "category": doc["category"],
                "metadata": {
                    "filename": doc["filename"],
                    "doc_id": doc.get("doc_id", doc["filename"]),
                    "version": doc.get("version", "1.0"),
                    "effective_from": doc.get("effective_from"),
                    "effective_to": doc.get("effective_to"),
                    "owner_office": doc.get("owner_office"),
                    "is_active": bool(doc.get("is_active", True)),
                    "sensitivity": doc.get("sensitivity", "public"),
                    "section": section,
                    "section_slug": section_slug,
                    "page": page,
                    "word_count": len(chunk_text.split()),
                    "char_count": len(chunk_text),
                },
            })

    return all_chunks


def ingest_to_qdrant(
    chunks: list[dict],
    collection_name: str = "sahaysetu_policies",
    batch_size: int = 100,
) -> None:
    """Upload chunks to Qdrant with embeddings and payload indexes."""
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
    except ImportError as exc:
        raise RuntimeError(
            "qdrant-client not installed. Run: pip install qdrant-client"
        ) from exc

    if not chunks:
        raise ValueError("Refusing to ingest empty chunk list; keeping existing collection intact.")

    # Compute embeddings BEFORE deleting/recreating the live collection so any
    # model or network failure leaves the existing index untouched.
    print(f"[INFO] Embedding {len(chunks)} chunks...")
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)

    url = settings.QDRANT_URL
    api_key = settings.QDRANT_API_KEY

    if not url:
        print("[INFO] QDRANT_URL not set — using in-memory Qdrant (data lost on restart)")
        client = QdrantClient(":memory:")
    else:
        client = QdrantClient(url=url, api_key=api_key or None, timeout=20)

    print(f"[INFO] Recreating collection '{collection_name}'...")
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=_EMBEDDING_DIM, distance=Distance.COSINE),
    )

    client.create_payload_index(
        collection_name=collection_name,
        field_name="category",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="is_active",
        field_schema=PayloadSchemaType.BOOL,
    )

    print("[INFO] Uploading to Qdrant...")
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_vectors = vectors[i : i + batch_size]
        points = [
            PointStruct(
                id=i + j,
                vector=batch_vectors[j],
                payload={
                    "chunk_id": batch_chunks[j]["chunk_id"],
                    "text": batch_chunks[j]["text"],
                    "source": batch_chunks[j]["source"],
                    "category": batch_chunks[j]["category"],
                    "is_active": bool(batch_chunks[j]["metadata"].get("is_active", True)),
                    "version": batch_chunks[j]["metadata"].get("version", "1.0"),
                    "metadata": batch_chunks[j]["metadata"],
                },
            )
            for j in range(len(batch_chunks))
        ]
        client.upsert(collection_name=collection_name, points=points)
        print(f"  Uploaded {i + len(points)} / {len(chunks)}")

    print(f"[INFO] Ingestion complete - {len(chunks)} chunks in Qdrant")


# ── Retrieval ────────────────────────────────────────────────────────────────

class QdrantRetriever:
    """Production retriever with Qdrant vector search, active-policy filter & reranking."""

    def __init__(self, collection_name: str = "sahaysetu_policies"):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client not installed. Run: pip install qdrant-client"
            ) from exc

        url = settings.QDRANT_URL
        api_key = settings.QDRANT_API_KEY

        if not url:
            raise RuntimeError(
                "QDRANT_URL not set in .env — set it to use QdrantRetriever, "
                "or use RAG_PROVIDER=stub for offline mode"
            )

        self.client = QdrantClient(url=url, api_key=api_key or None, timeout=20)
        self.collection = collection_name

    def _search_with_retry(
        self,
        query_vec: list[float],
        limit: int,
        query_filter: dict | None = None,
        score_threshold: float | None = None,
    ):
        import time

        if query_filter is not None:
            from qdrant_client.models import Filter
            query_filter = Filter(**query_filter)
        last_exc = None
        for attempt in range(2):
            try:
                if hasattr(self.client, "query_points"):
                    qp_kwargs = {
                        "collection_name": self.collection,
                        "query": query_vec,
                        "limit": limit,
                    }
                    if query_filter is not None:
                        qp_kwargs["query_filter"] = query_filter
                    if score_threshold is not None:
                        qp_kwargs["score_threshold"] = score_threshold
                    return self.client.query_points(**qp_kwargs).points

                kwargs = {
                    "collection_name": self.collection,
                    "query_vector": query_vec,
                    "limit": limit,
                }
                if query_filter is not None:
                    kwargs["query_filter"] = query_filter
                if score_threshold is not None:
                    kwargs["score_threshold"] = score_threshold
                return self.client.search(**kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt == 0 and "timed out" in str(exc).lower():
                    time.sleep(0.5)
                    continue
                raise
        raise last_exc  # pragma: no cover

    def retrieve(
        self,
        category: str,
        query: str,
        k: int = 2,
        rerank: bool = True,
        score_threshold: float | None = None,
    ) -> list[tuple[str, str]]:
        """Retrieve top-k active policy chunks for the query."""
        if score_threshold is None:
            score_threshold = settings.RAG_SCORE_THRESHOLD
        query_text = f"{category}: {query}"
        query_vec = embed_single(query_text)
        fetch_k = k * 2 if rerank else k

        active_filter = {"key": "is_active", "match": {"value": True}}
        cat_active_filter = {
            "must": [
                {"key": "category", "match": {"value": category}},
                active_filter,
            ]
        }

        # Fail closed on missing indexes. The caller flags outages for review.
        results = self._search_with_retry(
            query_vec, limit=fetch_k, query_filter=cat_active_filter,
            score_threshold=score_threshold,
        )

        if not results:
            results = self._search_with_retry(
                query_vec,
                limit=fetch_k,
                query_filter={"must": [active_filter]},
                score_threshold=score_threshold,
            )

        candidates = [
            (r.payload["source"], r.payload["text"], r.score) for r in results
        ]

        if rerank and len(candidates) > k:
            candidates = self._rerank_by_keywords(query, candidates)

        return [(src, txt) for src, txt, _ in candidates[:k]]

    def _rerank_by_keywords(
        self, query: str, candidates: list[tuple[str, str, float]]
    ) -> list[tuple[str, str, float]]:
        """Rerank candidates by keyword overlap (hybrid search)."""
        query_words = set(query.lower().split())
        scored = []
        for src, txt, vec_score in candidates:
            chunk_words = set(txt.lower().split())
            overlap = len(query_words & chunk_words)
            hybrid_score = vec_score + (overlap * 0.01)
            scored.append((src, txt, hybrid_score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored


# ── CLI commands ─────────────────────────────────────────────────────────────

def cmd_preview():
    """Preview chunks without uploading to Qdrant."""
    print("[INFO] Loading documents...")
    docs = load_all_documents(settings.POLICY_DOCS_DIR)
    print(f"[INFO] Loaded {len(docs)} active policy documents")
    for doc in docs:
        print(
            f"  - {doc['filename']}: {doc['word_count']} words, "
            f"category={doc['category']}, version={doc.get('version')}, active={doc.get('is_active')}"
        )

    print("\n[INFO] Chunking with Markdown-aware semantic strategy...")
    chunks = build_chunks_from_documents(docs, chunking_strategy="sliding", threshold=0.75)
    lens = [c["metadata"]["char_count"] for c in chunks]
    print(
        f"[INFO] Created {len(chunks)} chunks "
        f"(min={min(lens)}, max={max(lens)}, avg={sum(lens)/len(lens):.0f} chars)"
    )

    preview_path = settings.POLICY_DOCS_DIR.parent / "policy_chunks_preview.jsonl"
    with open(preview_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"\n[INFO] Preview written to {preview_path}")
    print("\nFirst 3 chunks:")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i} ---")
        print(f"ID:       {chunk['chunk_id']}")
        print(f"Source:   {chunk['source']}")
        print(f"Category: {chunk['category']}")
        print(f"Length:   {chunk['metadata']['char_count']} chars")
        print(f"Text:     {chunk['text'][:200]}...")


def cmd_ingest():
    """Ingest active policy documents into Qdrant."""
    print("[INFO] Loading documents...")
    docs = load_all_documents(settings.POLICY_DOCS_DIR)
    print(f"[INFO] Loaded {len(docs)} active documents")

    print("\n[INFO] Chunking...")
    chunks = build_chunks_from_documents(docs, chunking_strategy="sliding", threshold=0.75)
    print(f"[INFO] Created {len(chunks)} chunks")

    print("\n[INFO] Ingesting to Qdrant...")
    ingest_to_qdrant(chunks)
    print("\n[INFO] Done - set RAG_PROVIDER=qdrant in .env to activate")


def cmd_query(query: str, category: str, k: int = 3):
    """Test retrieval."""
    print(f"[INFO] Query: {query}")
    print(f"[INFO] Category: {category}")
    retriever = QdrantRetriever()
    results = retriever.retrieve(category=category, query=query, k=k)
    print(f"\n[INFO] Retrieved {len(results)} chunks:\n")
    for i, (source, text) in enumerate(results, start=1):
        print(f"--- Result {i} ---")
        print(f"Source: {source}")
        print(f"Text:   {text[:300]}...\n")


def cmd_eval(k: int = 3):
    """Run RAG evaluation (Precision/Recall/F1/MRR/NDCG@k) against ground truth."""
    from app.rag.evaluation import evaluate_retriever, load_ground_truth

    gt_path = settings.POLICY_DOCS_DIR.parent / "rag_eval_ground_truth.jsonl"
    ground_truth = load_ground_truth(gt_path)
    if not ground_truth:
        print(f"[ERROR] No ground truth found at {gt_path}")
        return

    retriever = QdrantRetriever()
    results = evaluate_retriever(retriever, ground_truth, k=k)
    print("=" * 60)
    print(f"RAG EVALUATION RESULTS (k={k})")
    print("=" * 60)
    print(f"Precision@{k}:  {results['precision_at_k']:.3f}")
    print(f"Recall@{k}:     {results['recall_at_k']:.3f}")
    print(f"F1 Score:      {results['f1']:.3f}")
    print(f"MRR:           {results['mrr']:.3f}")
    print(f"NDCG@{k}:       {results['ndcg_at_k']:.3f}")
    print(f"Total queries: {results['total_queries']}")
    print("=" * 60)

    out_path = settings.POLICY_DOCS_DIR.parent / "rag_eval_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Detailed results written to {out_path}")


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="SahaySetu RAG Knowledge Base")
    parser.add_argument("--preview", "--dry-run", dest="preview", action="store_true", help="Preview chunks without uploading")
    parser.add_argument("--ingest", action="store_true", help="Ingest policy docs to Qdrant")
    parser.add_argument("--query", type=str, help="Test query string")
    parser.add_argument("--category", type=str, default="General", help="Policy category")
    parser.add_argument("--k", type=int, default=3, help="Number of results")
    parser.add_argument("--eval", action="store_true", help="Run RAG evaluation")
    args = parser.parse_args()

    if args.preview:
        cmd_preview()
    elif args.ingest:
        cmd_ingest()
    elif args.query:
        cmd_query(args.query, args.category, args.k)
    elif args.eval:
        cmd_eval(k=args.k)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
