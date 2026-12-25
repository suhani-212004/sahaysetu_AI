"""Markdown-aware semantic chunking — splits documents by section & meaning.

Preserves Markdown headings, bullet/numbered lists, and paragraphs while
enforcing the maximum size and merging short chunks where space permits.

Usage:
    chunker = SemanticChunker(strategy="sliding", threshold=0.75)
    sections = chunker.chunk_sections(markdown_text)   # with section metadata
    chunks = chunker.chunk_document(markdown_text)     # list[str]
"""

from __future__ import annotations

import re
from typing import Literal

import numpy as np

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_LIST_ITEM_RE = re.compile(r"^(?:[-*+]|\d+\.)\s+")


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "overview"


class SemanticChunker:
    """Chunk documents by Markdown sections + sentence semantic similarity."""

    def __init__(
        self,
        strategy: Literal["sliding", "clustering"] = "sliding",
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.75,
        min_chunk_size: int = 100,
        max_chunk_size: int = 800,
        model=None,
    ):
        if min_chunk_size < 1 or max_chunk_size < min_chunk_size:
            raise ValueError("max_chunk_size must be >= min_chunk_size")
        self.strategy = strategy
        self.model_name = model_name
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def chunk_document(self, text: str) -> list[str]:
        """Split document into semantically coherent chunks (list of strings)."""
        return [item["text"] for item in self.chunk_sections(text)]

    def chunk_sections(self, text: str) -> list[dict]:
        """Split Markdown/plain text into bounded chunks with section metadata."""
        if not text or not text.strip():
            return []

        raw_sections = self._parse_markdown_sections(text)
        output: list[dict] = []

        for sec in raw_sections:
            heading = sec["section"]
            slug = sec["section_slug"]
            body = sec["body"].strip()
            if not body:
                continue

            prefix = f"{heading}\n" if heading else ""
            if len(prefix) >= self.max_chunk_size:
                body, prefix = prefix + body, ""
            max_body = self.max_chunk_size - len(prefix)

            # If the whole section fits comfortably, keep it intact for retrieval coherence.
            if len(body) <= max_body:
                chunk_text = f"{prefix}{body}".strip()
                output.append({"text": chunk_text, "section": heading, "section_slug": slug})
                continue

            units = self._split_units(body)
            if len(units) <= 1:
                grouped = units
            else:
                embeddings = self.model.encode(units, normalize_embeddings=True)
                if self.strategy == "sliding":
                    grouped = self._sliding_window(units, embeddings)
                else:
                    grouped = self._hierarchical_clustering(units, embeddings)

            # Enforce max_chunk_size inside each section, preserving heading prefix
            bounded = self._bound_section_chunks(grouped, prefix, max_body)
            for chunk_text in bounded:
                output.append({"text": chunk_text, "section": heading, "section_slug": slug})

        return self._merge_undersized(output)

    def _parse_markdown_sections(self, text: str) -> list[dict]:
        """Group content under its nearest Markdown heading (H2/H3 preferred)."""
        lines = text.splitlines()
        sections: list[dict] = []
        h1_title = ""
        h2_title = ""
        current_title = ""
        current_lines: list[str] = []

        def flush():
            body = "\n".join(current_lines).strip()
            # Drop boilerplate-only disclaimer headings if completely empty
            if body:
                title = current_title or h1_title or "Overview"
                sections.append(
                    {"section": title, "section_slug": slugify(title), "body": body}
                )

        for raw_line in lines:
            m = _HEADING_RE.match(raw_line.strip())
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()
                if level == 1:
                    flush()
                    current_lines = []
                    h1_title = title
                    h2_title = ""
                    current_title = title
                elif level == 2:
                    flush()
                    current_lines = []
                    h2_title = title
                    current_title = title
                else:
                    flush()
                    current_lines = []
                    current_title = f"{h2_title} — {title}" if h2_title else title
            else:
                current_lines.append(raw_line)
        flush()

        # If a section body is just the italic mock disclaimer under H1, fold it out
        cleaned = []
        for s in sections:
            body_stripped = s["body"].strip()
            if (
                s["section"] == h1_title
                and len(sections) > 1
                and len(body_stripped) < self.min_chunk_size
                and body_stripped.startswith("*")
                and body_stripped.endswith("*")
            ):
                continue
            cleaned.append(s)
        return cleaned or sections

    def _split_units(self, text: str) -> list[str]:
        """Split a section body into paragraph, list-item, and sentence units."""
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
        units: list[str] = []
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            # Keep markdown tables or compact bullet lists as coherent lines
            if all(_LIST_ITEM_RE.match(ln) or ln.startswith("|") for ln in lines):
                units.extend(lines)
            else:
                merged = " ".join(lines)
                sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", merged)
                units.extend(s.strip() for s in sents if s.strip())
        return units

    def _split_sentences(self, text: str) -> list[str]:
        """Backward-compatible sentence splitter."""
        text = re.sub(r"\s+", " ", text).strip()
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if s.strip()]

    def _sliding_window(self, units: list[str], embeddings: np.ndarray) -> list[str]:
        chunks = []
        current = [units[0]]
        for i in range(1, len(units)):
            sim = float(np.dot(embeddings[i], embeddings[i - 1]))
            if sim >= self.threshold:
                current.append(units[i])
            else:
                chunks.append("\n".join(current))
                current = [units[i]]
        if current:
            chunks.append("\n".join(current))
        return chunks

    def _hierarchical_clustering(self, units: list[str], embeddings: np.ndarray) -> list[str]:
        from sklearn.cluster import AgglomerativeClustering

        n_clusters = max(2, len(units) // 5)
        labels = AgglomerativeClustering(
            n_clusters=n_clusters, metric="cosine", linkage="average"
        ).fit_predict(embeddings)

        clusters: dict[int, list[str]] = {}
        ordered_labels: list[int] = []
        for unit, label in zip(units, labels):
            if label not in clusters:
                ordered_labels.append(label)
            clusters.setdefault(label, []).append(unit)
        return ["\n".join(clusters[lbl]) for lbl in ordered_labels]

    def _hard_wrap(self, text: str, max_len: int) -> list[str]:
        """Force-split text along word boundaries so every piece <= max_len."""
        if len(text) <= max_len:
            return [text]
        from textwrap import wrap
        return wrap(text, width=max_len, break_long_words=True, break_on_hyphens=False)

    def _bound_section_chunks(self, grouped: list[str], prefix: str, max_body: int) -> list[str]:
        """Merge tiny pieces & force-split oversized ones while keeping prefix."""
        pieces: list[str] = []
        for g in grouped:
            if len(g) <= max_body:
                pieces.append(g)
            else:
                for line in g.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    if len(line) <= max_body:
                        pieces.append(line)
                    else:
                        pieces.extend(self._hard_wrap(line, max_body))

        # Re-pack adjacent pieces up to max_body so we don't produce fragmented lines
        packed: list[str] = []
        cur = ""
        for p in pieces:
            if not cur:
                cur = p
            elif len(cur) + 1 + len(p) <= max_body:
                cur = f"{cur}\n{p}"
            else:
                packed.append(f"{prefix}{cur}".strip())
                cur = p
        if cur:
            packed.append(f"{prefix}{cur}".strip())
        return packed

    def _merge_undersized(self, chunks: list[dict]) -> list[dict]:
        """Merge chunks shorter than min_chunk_size into an adjacent chunk <= max_chunk_size."""
        if len(chunks) <= 1:
            return chunks

        merged: list[dict] = []
        for ch in chunks:
            if (
                merged
                and len(merged[-1]["text"]) < self.min_chunk_size
                and len(merged[-1]["text"]) + 2 + len(ch["text"]) <= self.max_chunk_size
            ):
                prev = merged[-1]
                prev["text"] = f"{prev['text']}\n\n{ch['text']}"
                # Keep slug of whichever chunk carried more content
                if len(ch["text"]) > len(prev["text"]) / 2:
                    prev["section"] = ch["section"]
                    prev["section_slug"] = ch["section_slug"]
            elif (
                merged
                and len(ch["text"]) < self.min_chunk_size
                and len(merged[-1]["text"]) + 2 + len(ch["text"]) <= self.max_chunk_size
            ):
                merged[-1]["text"] = f"{merged[-1]['text']}\n\n{ch['text']}"
            else:
                merged.append(dict(ch))

        # Final forward pass if the very first item remained undersized
        if (
            len(merged) > 1
            and len(merged[0]["text"]) < self.min_chunk_size
            and len(merged[0]["text"]) + 2 + len(merged[1]["text"]) <= self.max_chunk_size
        ):
            merged[1]["text"] = f"{merged[0]['text']}\n\n{merged[1]['text']}"
            merged.pop(0)

        return [c for c in merged if c["text"].strip()]
