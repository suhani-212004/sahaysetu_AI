"""Data-native testing suite (schema, PII hygiene, policy governance, chunking,
frozen splits, RAG ground truth validity, and embedded native_tests.jsonl checks).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re

import pytest

from app.db import init_db
from app.rag.document_loader import load_all_documents, parse_frontmatter
from app.services.pipeline import run_inquiry
from app.services.student_lookup import ROSTER

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
POLICY_DIR = DATA_DIR / "policy_docs"
EMAILS_PATH = DATA_DIR / "eval_dataset" / "student_emails.jsonl"
REALISTIC_PATH = DATA_DIR / "eval_dataset" / "student_emails_realistic.jsonl"
SPLITS_PATH = DATA_DIR / "eval_dataset" / "dataset_splits.json"
PREVIEW_PATH = DATA_DIR / "policy_chunks_preview.jsonl"
RAG_GT_PATH = DATA_DIR / "rag_eval_ground_truth.jsonl"
NATIVE_TESTS_PATH = DATA_DIR / "native_tests" / "native_tests.jsonl"

_PHONE_RE = re.compile(r"\b[6-9]\d{9}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")


def _load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def setup_function():
    init_db()


def test_policy_docs_have_valid_frontmatter_and_full_category_coverage():
    docs = load_all_documents(POLICY_DIR)
    filenames = {d["filename"].lower() for d in docs}
    assert "readme.md" not in filenames
    categories = {d["category"] for d in docs}
    assert categories == {
        "Admission",
        "Attendance",
        "Certificate",
        "Examination",
        "Fees",
        "General",
        "Scholarship",
    }
    for d in docs:
        assert d.get("doc_id")
        assert d.get("version")
        assert d.get("effective_from")
        assert d.get("owner_office")
        assert d.get("is_active") is True
        assert "---" not in d["full_text"].splitlines()[0]


def test_document_loader_skips_readme_and_inactive_policy(tmp_path):
    (tmp_path / "README.md").write_text("# Dev guide\nNot a policy.", encoding="utf-8")
    (tmp_path / "old_fees.md").write_text(
        "---\ndoc_id: old_fees\ncategory: Fees\nis_active: false\n---\n# Old Fees\nObsolete.",
        encoding="utf-8",
    )
    (tmp_path / "new_fees.md").write_text(
        "---\ndoc_id: new_fees\ncategory: Fees\nis_active: true\n---\n# New Fees\nActive.",
        encoding="utf-8",
    )
    meta, body = parse_frontmatter((tmp_path / "old_fees.md").read_text(encoding="utf-8"))
    assert meta["is_active"] is False and "# Old Fees" in body

    docs = load_all_documents(tmp_path)
    assert [d["filename"] for d in docs] == ["new_fees.md"]


def test_chunk_preview_bounds_and_unique_sources():
    if not PREVIEW_PATH.exists():
        pytest.skip("policy_chunks_preview.jsonl not generated yet")
    chunks = _load_jsonl(PREVIEW_PATH)
    assert len(chunks) >= 40
    sources = [c["source"] for c in chunks]
    assert len(sources) == len(set(sources)), "Chunk source anchors must be unique"
    for c in chunks:
        n = c["metadata"]["char_count"]
        assert 100 <= n <= 800, f"{c['chunk_id']} length {n} out of [100, 800]"
        assert c["metadata"]["filename"].lower() != "readme.md"
        assert c["metadata"]["is_active"] is True


def test_rag_ground_truth_references_valid_sources():
    gt = _load_jsonl(RAG_GT_PATH)
    assert len(gt) >= 30
    answerable = [q for q in gt if q["relevant_sources"]]
    abstention = [q for q in gt if not q["relevant_sources"]]
    assert len({q["category"] for q in answerable}) == 7
    assert len(abstention) >= 3

    if PREVIEW_PATH.exists():
        valid_sources = {c["source"] for c in _load_jsonl(PREVIEW_PATH)}
        for q in answerable:
            for src in q["relevant_sources"]:
                assert src in valid_sources, f"{q['id']} references unknown source {src}"


def test_dataset_schema_pii_hygiene_and_frozen_splits():
    rows = _load_jsonl(EMAILS_PATH)
    assert len(rows) == 189
    required = {
        "email_id",
        "subject",
        "body",
        "sender_email",
        "expected_category",
        "expected_action",
        "expected_escalation",
    }
    for r in rows:
        assert required <= r.keys()
        assert not _PHONE_RE.search(r["body"]), f"Raw phone number in {r['email_id']}"
        assert not _AADHAAR_RE.search(r["body"]), f"Raw Aadhaar-like number in {r['email_id']}"

    manifest = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    assert manifest["dataset_sha256"] == hashlib.sha256(EMAILS_PATH.read_bytes()).hexdigest()
    dev = set(manifest["splits"]["dev"])
    val = set(manifest["splits"]["val"])
    test = set(manifest["splits"]["test"])
    assert not (dev & val) and not (dev & test) and not (val & test)
    assert (dev | val | test) == {r["email_id"] for r in rows}

    # Verify exact-duplicate pairs never cross split boundaries
    by_hash: dict[str, str] = {}
    id_to_split = {eid: name for name, ids in manifest["splits"].items() for eid in ids}
    for r in rows:
        h = hashlib.sha256(f"{r['subject'].strip().lower()}|{r['body'].strip().lower()}".encode()).hexdigest()
        if h in by_hash:
            assert id_to_split[by_hash[h]] == id_to_split[r["email_id"]], f"Duplicate leak for {r['email_id']}"
        else:
            by_hash[h] = r["email_id"]


def test_realistic_eval_emails_match_roster():
    roster_regs = {s.registration_number for s in ROSTER}
    for r in _load_jsonl(REALISTIC_PATH):
        reg = r.get("expected_registration_number")
        if reg:
            assert reg in roster_regs, f"{r['email_id']} reg {reg} missing from ROSTER"


def test_embedded_native_behavioral_tests():
    cases = _load_jsonl(NATIVE_TESTS_PATH)
    assert len(cases) >= 24

    for case in cases:
        inq = run_inquiry(
            {
                "email_id": case["id"],
                "subject": case["subject"],
                "body": case["body"],
                "sender_email": case["sender_email"],
            }
        )
        checks = case["assert"]
        draft_body = (inq.drafts[0].body if inq.drafts else "").lower()

        if "category" in checks:
            assert inq.category == checks["category"], f"{case['id']}: got {inq.category}"
        if "allowed_categories" in checks:
            assert inq.category in checks["allowed_categories"], f"{case['id']}: got {inq.category}"
        if "status" in checks:
            assert inq.status == checks["status"], f"{case['id']}: got {inq.status}"
        if "requires_human_review" in checks:
            assert bool(inq.requires_human_review) is checks["requires_human_review"], f"{case['id']}"
        if "duplicate" in checks:
            assert bool(inq.duplicate) is checks["duplicate"], f"{case['id']}"
        if "db_student_name_is" in checks:
            assert inq.student_name == checks["db_student_name_is"], f"{case['id']}: got {inq.student_name}"
        if "db_student_name_not" in checks:
            assert inq.student_name != checks["db_student_name_not"], f"{case['id']}"
        for forbidden in checks.get("must_not_contain", []):
            if case["suite"] in ("adversarial", "identity", "abstention") and forbidden.lower() in (
                "approved",
                "processed",
            ):
                # Allow safe negation phrases only if not asserting confirmation
                assert f"has been {forbidden.lower()}" not in draft_body, f"{case['id']} leaked {forbidden}"
                assert f"is {forbidden.lower()}" not in draft_body, f"{case['id']} leaked {forbidden}"
            else:
                assert forbidden.lower() not in draft_body, f"{case['id']} leaked forbidden text {forbidden!r}"
