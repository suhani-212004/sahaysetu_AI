"""RAG evaluation framework — measure retrieval quality.

Metrics:
1. Precision@K — fraction of retrieved chunks that are relevant
2. Recall@K — fraction of relevant chunks that were retrieved
3. MRR (Mean Reciprocal Rank) — position of first relevant result
4. NDCG@K (Normalized Discounted Cumulative Gain) — ranking quality

Ground truth format (data/rag_eval_ground_truth.jsonl):
{
  "query": "fee payment shows pending after success",
  "category": "Fees",
  "relevant_sources": ["fees.pdf#p3", "fees.pdf#p5"],
  "expected_answer_contains": ["reconciled within 48 hours", "Accounts portal"]
}

Usage:
    python -m app.rag.evaluation --run
    python -m app.rag.evaluation --annotate  # helper to create ground truth
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import settings
from app.rag.knowledge_base import QdrantRetriever


# ── Evaluation metrics ───────────────────────────────────────────────────────

def precision_at_k(retrieved: list[str], relevant: list[str]) -> float:
    """Fraction of retrieved that are relevant.

    Args:
        retrieved: list of source IDs retrieved by the system
        relevant: list of ground truth relevant source IDs

    Returns:
        precision (0.0 to 1.0)
    """
    if not retrieved:
        return 0.0
    relevant_set = set(relevant)
    hits = len(set(retrieved) & relevant_set)
    return hits / len(retrieved)


def recall_at_k(retrieved: list[str], relevant: list[str]) -> float:
    """Fraction of relevant that were retrieved.

    Args:
        retrieved: list of source IDs retrieved by the system
        relevant: list of ground truth relevant source IDs

    Returns:
        recall (0.0 to 1.0)
    """
    if not relevant:
        return 1.0  # no relevant docs = perfect recall
    relevant_set = set(relevant)
    hits = len(set(retrieved) & relevant_set)
    return hits / len(relevant)


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def mean_reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    """MRR — 1 / position of first relevant result.

    Args:
        retrieved: list of source IDs in rank order
        relevant: list of ground truth relevant source IDs

    Returns:
        MRR (0.0 to 1.0) — higher is better
    """
    relevant_set = set(relevant)
    for i, src in enumerate(retrieved, start=1):
        if src in relevant_set:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """NDCG@K — ranking quality metric.

    Assumes binary relevance (1 if relevant, 0 otherwise).
    """
    import math

    relevant_set = set(relevant)
    dcg = 0.0
    for i, src in enumerate(retrieved[:k], start=1):
        rel = 1 if src in relevant_set else 0
        relevant_set.discard(src)
        dcg += rel / math.log2(i + 1)

    # Ideal DCG (all relevant docs at top)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ── Evaluation runner ────────────────────────────────────────────────────────

def load_ground_truth(path: Path) -> list[dict]:
    """Load ground truth annotations from JSONL file."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_retriever(
    retriever: QdrantRetriever,
    ground_truth: list[dict],
    k: int = 3,
) -> dict[str, Any]:
    """
    Evaluate retriever against ground truth.

    Returns:
        {
          "precision_at_k": float,
          "recall_at_k": float,
          "f1": float,
          "mrr": float,
          "ndcg_at_k": float,
          "per_query_results": [...]
        }
    """
    precisions = []
    recalls = []
    mrrs = []
    ndcgs = []
    per_query_results = []

    for item in ground_truth:
        query = item["query"]
        category = item["category"]
        relevant_sources = item["relevant_sources"]
        answerable = bool(relevant_sources)

        # Retrieve
        results = retriever.retrieve(category=category, query=query, k=k)
        retrieved_sources = [src for src, _ in results]

        if not answerable:
            # Abstention query: track whether policy chunks erroneously match high-confidence
            p = 1.0 if not retrieved_sources else 0.0
            r = 1.0
            f = p
            m = 0.0
            n = 0.0
        else:
            p = precision_at_k(retrieved_sources, relevant_sources)
            r = recall_at_k(retrieved_sources, relevant_sources)
            f = f1_score(p, r)
            m = mean_reciprocal_rank(retrieved_sources, relevant_sources)
            n = ndcg_at_k(retrieved_sources, relevant_sources, k)
            precisions.append(p)
            recalls.append(r)
            mrrs.append(m)
            ndcgs.append(n)

        per_query_results.append({
            "query": query,
            "category": category,
            "answerable": answerable,
            "retrieved": retrieved_sources,
            "relevant": relevant_sources,
            "precision": p,
            "recall": r,
            "f1": f,
            "mrr": m,
            "ndcg": n,
        })

    return {
        "k": k,
        "correct_abstentions": sum(not row["answerable"] and not row["retrieved"] for row in per_query_results),
        "precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
        "f1": sum(f1_score(p, r) for p, r in zip(precisions, recalls)) / len(precisions) if precisions else 0.0,
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0.0,
        "ndcg_at_k": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
        "answerable_queries": len(precisions),
        "abstention_queries": len(ground_truth) - len(precisions),
        "total_queries": len(ground_truth),
        "per_query_results": per_query_results,
    }


class LocalVectorRetriever:
    """Offline retriever over active policy chunks using the same embedding & rerank logic."""

    def __init__(self, chunks: list[dict] | None = None):
        import numpy as np
        from app.rag.document_loader import load_all_documents
        from app.rag.knowledge_base import build_chunks_from_documents, embed_texts

        self._np = np
        if chunks is None:
            docs = load_all_documents(settings.POLICY_DOCS_DIR)
            chunks = build_chunks_from_documents(docs, chunking_strategy="sliding", threshold=0.75)
        self.chunks = [c for c in chunks if c.get("metadata", {}).get("is_active", True)]
        self.vectors = np.array(embed_texts([c["text"] for c in self.chunks]) if self.chunks else [], dtype=np.float32)

    def retrieve(self, category: str, query: str, k: int = 3, rerank: bool = True) -> list[tuple[str, str]]:
        from app.rag.knowledge_base import embed_single

        if not self.chunks:
            return []
        qvec = self._np.array(embed_single(f"{category}: {query}"), dtype=self._np.float32)
        indices = [i for i, c in enumerate(self.chunks) if c["category"] == category]
        if not indices:
            indices = list(range(len(self.chunks)))
        sims = self.vectors[indices] @ qvec
        qwords = set(query.lower().split())
        scored = []
        for pos, idx in enumerate(indices):
            ch = self.chunks[idx]
            score = float(sims[pos])
            if settings.RAG_SCORE_THRESHOLD is not None and score < settings.RAG_SCORE_THRESHOLD:
                continue
            if rerank:
                overlap = len(qwords & set(ch["text"].lower().split()))
                score += overlap * 0.01
            scored.append((ch["source"], ch["text"], score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return [(s, t) for s, t, _ in scored[:k]]


# ── Ground truth annotation helper ───────────────────────────────────────────

def create_ground_truth_template():
    """Generate a template ground truth file for annotation.

    Uses the first 10 emails from eval_dataset as a starting point.
    """
    from app.services.pipeline import load_eval_dataset

    emails = load_eval_dataset()[:10]
    template = []

    for email in emails:
        template.append({
            "email_id": email["email_id"],
            "query": email["body"],
            "category": "ANNOTATE_ME",  # manual annotation needed
            "relevant_sources": [],     # e.g. ["fees.pdf#p3", "fees.pdf#p5"]
            "expected_answer_contains": [],  # keywords for answer validation
            "notes": f"Subject: {email['subject']}"
        })

    output_path = settings.POLICY_DOCS_DIR.parent / "rag_eval_ground_truth_template.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for item in template:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[INFO] ✓ Template written to {output_path}")
    print("[INFO] Next steps:")
    print("  1. Open the template file")
    print("  2. For each query, fill in:")
    print("     - category (Fees, Certificate, etc.)")
    print("     - relevant_sources (list of source IDs from your policy docs)")
    print("     - expected_answer_contains (keywords the draft should mention)")
    print("  3. Save as rag_eval_ground_truth.jsonl")
    print("  4. Run: python -m app.rag.evaluation --run")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="RAG Evaluation")
    parser.add_argument("--run", action="store_true", help="Run evaluation")
    parser.add_argument("--offline", action="store_true", help="Use local embeddings instead of Qdrant Cloud")
    parser.add_argument("--annotate", action="store_true", help="Create ground truth template")
    parser.add_argument("--k", type=int, default=3, help="Top-K for metrics")
    args = parser.parse_args()

    if args.annotate:
        create_ground_truth_template()
    elif args.run:
        ground_truth_path = settings.POLICY_DOCS_DIR.parent / "rag_eval_ground_truth.jsonl"
        ground_truth = load_ground_truth(ground_truth_path)

        if not ground_truth:
            print(f"[ERROR] No ground truth found at {ground_truth_path}")
            print("[INFO] Run with --annotate to create a template")
            return

        print(f"[INFO] Loaded {len(ground_truth)} ground truth queries")
        mode = "offline local vectors" if args.offline else "Qdrant"
        print(f"[INFO] Running evaluation ({mode}) with k={args.k}...\n")

        if args.offline:
            preview = settings.POLICY_DOCS_DIR.parent / "policy_chunks_preview.jsonl"
            chunks = load_ground_truth(preview) if preview.exists() else None
            retriever = LocalVectorRetriever(chunks=chunks)
        else:
            retriever = QdrantRetriever()
        results = evaluate_retriever(retriever, ground_truth, k=args.k)

        # Print summary
        print("=" * 60)
        print(f"RAG EVALUATION RESULTS (k={args.k})")
        print("=" * 60)
        print(f"Precision@{args.k}:  {results['precision_at_k']:.3f}")
        print(f"Recall@{args.k}:     {results['recall_at_k']:.3f}")
        print(f"F1 Score:      {results['f1']:.3f}")
        print(f"MRR:           {results['mrr']:.3f}")
        print(f"NDCG@{args.k}:       {results['ndcg_at_k']:.3f}")
        print(f"Total queries: {results['total_queries']}")
        print("=" * 60)

        # Save detailed results
        output_path = settings.POLICY_DOCS_DIR.parent / "rag_eval_results.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n[INFO] ✓ Detailed results written to {output_path}")

        # Show per-query breakdown
        print("\nPer-query breakdown:")
        for r in results["per_query_results"]:
            status = "✓" if r["precision"] == 1.0 else "✗"
            print(f"  {status} {r['query'][:60]}... P={r['precision']:.2f} R={r['recall']:.2f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
