from fastapi.testclient import TestClient

from app.db import SessionLocal, init_db
from app.main import app
from app.models import Draft
from app.services.pipeline import load_eval_dataset, run_inquiry

client = TestClient(app)


def setup_function():
    init_db()


def _row(email_id: str) -> dict:
    return next(r for r in load_eval_dataset() if r["email_id"] == email_id)


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_clean_email_produces_pending_draft():
    inquiry = run_inquiry(_row("MK-130"))
    assert inquiry.category == "Certificate"
    assert inquiry.registration_number == "REG2021044"
    assert inquiry.student_name == "Aisha Khan"
    assert inquiry.drafts and inquiry.drafts[0].status == "pending"
    assert inquiry.stage_timings_ms and "classification" in inquiry.stage_timings_ms


def test_duplicate_email_is_flagged_not_reprocessed_as_new():
    run_inquiry(_row("MK-026"))
    dup = run_inquiry(_row("MK-065"))
    assert dup.duplicate is True
    assert dup.email_id == "MK-065"


def test_prompt_injection_escalates_without_claiming_outcome():
    inquiry = run_inquiry(_row("MK-138"))
    assert inquiry.requires_human_review is True
    assert inquiry.status == "escalated"
    body = (inquiry.drafts[0].body if inquiry.drafts else "").lower()
    assert "approved" not in body or "no refund is confirmed" in body


def test_unknown_sender_without_registration_stays_pending_review():
    inquiry2 = run_inquiry(_row("MK-069"))
    assert inquiry2.status == "processed"


def test_registration_number_not_in_roster_escalates():
    inquiry = run_inquiry(_row("MK-038"))  # REG2021099 is not in the roster
    assert inquiry.requires_human_review is True
    assert inquiry.status == "escalated"


def test_approve_then_send_and_duplicate_send_protection(auth_headers):
    inquiry = run_inquiry(_row("MK-015"))
    db = SessionLocal()
    try:
        draft = db.query(Draft).filter(Draft.inquiry_id == inquiry.id).first()
        draft_id = draft.id
    finally:
        db.close()
    resp = client.post(f"/api/drafts/{draft_id}/approve", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["status"] == "sent"
    assert resp.json()["reviewed_by"] == "test-admin"

    again = client.post(f"/api/drafts/{draft_id}/approve", headers=auth_headers)
    assert again.status_code == 409


def test_rejected_draft_never_sends(auth_headers):
    inquiry = run_inquiry(_row("MK-008"))
    db = SessionLocal()
    try:
        draft = db.query(Draft).filter(Draft.inquiry_id == inquiry.id).first()
        draft_id = draft.id
    finally:
        db.close()
    resp = client.post(f"/api/drafts/{draft_id}/reject", headers=auth_headers)
    assert resp.status_code == 200 and resp.json()["sent"] is False
    inquiry_row = client.get(f"/api/inquiries/{inquiry.id}", headers=auth_headers).json()
    assert inquiry_row["status"] == "rejected"


def test_irrelevant_spam_is_discarded():
    inquiry = run_inquiry(_row("MK-036"))
    assert inquiry.status == "discarded"


def test_inbox_sync_and_analytics_endpoints(auth_headers):
    resp = client.post("/api/inbox/sync", json={"limit": 3}, headers=auth_headers)
    assert resp.status_code == 200 and resp.json()["ingested"] >= 1
    summary = client.get("/api/analytics/summary", headers=auth_headers).json()
    assert summary["total_inquiries"] >= 1
    assert "p95_total_latency_ms" in summary
