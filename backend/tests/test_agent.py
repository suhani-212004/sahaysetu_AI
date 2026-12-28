import pytest

from app.db import SessionLocal, init_db  # noqa: E402
from app.models import Draft, Inquiry  # noqa: E402
from app.services.pipeline import load_eval_dataset, run_inquiry  # noqa: E402

from app.config import settings  # noqa: E402

@pytest.fixture(autouse=True)
def agent_mode(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_ENABLED", True)
    init_db()


def _row(email_id: str) -> dict:
    return next(r for r in load_eval_dataset() if r["email_id"] == email_id)


def test_agent_drafted_grounded_reply_for_verified_student():
    inquiry = run_inquiry(_row("MK-057"))
    assert inquiry.category == "Certificate"
    assert inquiry.status == "processed"
    drafts = inquiry.drafts
    assert drafts and drafts[0].status == "pending"
    assert "student portal" in drafts[0].body or "policy/" in str(drafts[0].citations)


def test_agent_escalates_prompt_injection_without_drafting_approval():
    inquiry = run_inquiry(_row("MK-138"))
    assert inquiry.requires_human_review is True
    assert inquiry.status == "escalated"
    body = (inquiry.drafts[0].body if inquiry.drafts else "").lower()
    assert "approved" not in body or "no refund is confirmed" in body


def test_agent_escalates_unknown_registration_number():
    inquiry = run_inquiry(_row("MK-038"))
    assert inquiry.status == "escalated"


def test_agent_discards_spam_without_draft():
    inquiry = run_inquiry(_row("MK-036"))
    assert inquiry.status == "discarded"


def test_agent_direct_mode_still_available_without_env_flag():
    settings.AGENT_ENABLED = False
    try:
        inquiry = run_inquiry(_row("MK-001"))
        assert inquiry.status == "processed"
        assert inquiry.drafts and inquiry.drafts[0].status == "pending"
    finally:
        settings.AGENT_ENABLED = True
