"""Document loader — reads PDFs, TXT, MD and extracts text with metadata.

Supports:
- PDF (pypdf)
- Markdown (.md) with optional YAML front-matter
- Plain text (.txt)

Defense-in-depth rules:
- Non-policy guide files (README.md, files starting with '_' or '.') are skipped.
- YAML front-matter (doc_id, category, version, effective_from, effective_to,
  owner_office, is_active, sensitivity) is stripped before chunking/embedding.
- Inactive policies (is_active: false) are excluded by default so superseded
  circulars cannot be retrieved alongside current rules.
"""

from __future__ import annotations

import re
from pathlib import Path

IGNORED_FILENAMES = {"readme.md", "changelog.md", "license.md", "notes.md"}
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", re.DOTALL)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse simple key: value YAML front-matter without requiring PyYAML."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text

    meta: dict = {}
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        # Strip inline comments only outside quotes
        if val and val[0] not in ('"', "'") and " #" in val:
            val = val.split(" #", 1)[0].strip()
        if (len(val) >= 2) and (
            (val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")
        ):
            parsed: object = val[1:-1]
        elif val.lower() in ("null", "none", "~", ""):
            parsed = None
        elif val.lower() == "true":
            parsed = True
        elif val.lower() == "false":
            parsed = False
        else:
            parsed = val
        meta[key] = parsed

    body = text[match.end() :]
    return meta, body


def infer_category_from_filename(filename: str) -> str:
    """Map filename keywords to policy categories."""
    fname_lower = filename.lower()

    category_keywords = {
        "Fees": ["fee", "payment", "tuition", "refund", "billing"],
        "Certificate": ["certificate", "bonafide", "noc", "transcript", "character"],
        "Examination": ["exam", "test", "revaluation", "hall ticket", "admit card"],
        "Attendance": ["attendance", "leave", "medical", "condonation"],
        "Scholarship": ["scholarship", "merit", "financial aid", "stipend"],
        "Admission": ["admission", "enrollment", "registration", "document verification"],
        "General": ["general", "facilities", "complaint", "library", "hostel"],
    }

    for category, keywords in category_keywords.items():
        if any(kw in fname_lower for kw in keywords):
            return category

    return "General"


def _build_policy_meta(path: Path, frontmatter: dict) -> dict:
    return {
        "doc_id": frontmatter.get("doc_id") or path.stem,
        "version": str(frontmatter.get("version") or "1.0"),
        "effective_from": frontmatter.get("effective_from"),
        "effective_to": frontmatter.get("effective_to"),
        "owner_office": frontmatter.get("owner_office"),
        "is_active": frontmatter.get("is_active", True) is True,
        "sensitivity": frontmatter.get("sensitivity") or "public",
    }


def read_pdf(path: Path) -> dict:
    """Read PDF and return structured content."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf not installed. Run: pip install pypdf") from exc

    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": i, "text": text.strip()})

    full_text = "\n\n".join(p["text"] for p in pages)
    meta = _build_policy_meta(path, {})
    return {
        "filename": path.name,
        "category": infer_category_from_filename(path.name),
        "format": "pdf",
        "page_count": len(reader.pages),
        "pages": pages,
        "full_text": full_text,
        "word_count": len(full_text.split()),
        "char_count": len(full_text),
        **meta,
    }


def read_text(path: Path) -> dict:
    """Read plain text or markdown file, stripping optional YAML front-matter."""
    raw = path.read_text(encoding="utf-8")
    frontmatter, body = parse_frontmatter(raw)
    body = body.strip()
    meta = _build_policy_meta(path, frontmatter)
    category = frontmatter.get("category") or infer_category_from_filename(path.name)
    return {
        "filename": path.name,
        "category": category,
        "format": path.suffix.lstrip("."),
        "page_count": 1,
        "pages": [{"page": 1, "text": body}],
        "full_text": body,
        "word_count": len(body.split()),
        "char_count": len(body),
        **meta,
    }


def load_document(path: Path) -> dict:
    """Load a single document and return structured content + metadata."""
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return read_text(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def is_ignored_file(path: Path) -> bool:
    name = path.name.lower()
    return name in IGNORED_FILENAMES or name.startswith(".") or name.startswith("_")


def load_all_documents(policy_dir: Path, include_inactive: bool = False) -> list[dict]:
    """Load active policy documents from directory, skipping README/dev guides."""
    supported = {".pdf", ".txt", ".md"}
    root_dir = policy_dir.resolve()
    docs = []
    for file in sorted(policy_dir.iterdir()):
        if not file.is_file() or file.suffix.lower() not in supported:
            continue
        if is_ignored_file(file):
            print(f"[INFO] Skipping non-policy file: {file.name}")
            continue
        if not file.resolve().is_relative_to(root_dir):
            print(f"[WARN] Skipping file resolving outside policy directory: {file.name}")
            continue
        try:
            doc = load_document(file)
            if not include_inactive and not doc.get("is_active", True):
                print(f"[INFO] Skipping inactive policy: {file.name} (version={doc.get('version')})")
                continue
            docs.append(doc)
        except Exception as e:
            print(f"[WARN] Failed to load {file.name}: {e}")
    return docs
