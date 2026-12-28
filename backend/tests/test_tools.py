from fastapi.testclient import TestClient

from app.db import SessionLocal, init_db
from app.main import app
from app.models import Draft
from app.services.pipeline import load_eval_dataset, run_inquiry
from app.tools import execute_tool

client = TestClient(app)


def setup_function():
    init_db()


def _row(email_id: str) -> dict:
    return next(r for r in load_eval_dataset() if r["email_id"] == email_id)


def test_tool_contract_lists_only_safe_tools(auth_headers):
    payload = client.get("/api/tools", headers=auth_headers).json()
    names = {t["function"]["name"] for t in payload["tools"]}
    assert names == {"lookup_student", "search_policy", "write_draft", "escalate_inquiry"}
    assert all("send" not in n and "approve" not in n for n in names)
    assert "approve_and_send_draft" in payload["human_only"]


def test_live_tools_execute_route_is_removed(auth_headers):
    resp = client.post(
        "/api/tools/execute",
        json={"tool": "lookup_student", "arguments": {"registration_number": "REG2021001"}},
        headers=auth_headers,
    )
    assert resp.status_code in (404, 405)


def test_internal_dispatcher_rejects_unknown_and_human_only_tools():
    unknown = execute_tool("process_refund", {"order_id": "X"})
    assert unknown["error_code"] == "UNKNOWN_TOOL"

    guarded = execute_tool("approve_and_send_draft", {"draft_id": 1, "reviewer": "attacker"})
    assert guarded["error_code"] == "PERMISSION_DENIED"
    assert "human-only" in guarded["message"]


def test_lookup_student_tool_returns_verified_roster_record():
    outcome = execute_tool("lookup_student", {"registration_number": "REG2021001"})
    assert outcome["status"] == "success"
    assert outcome["data"]["verified"] is True
    assert outcome["data"]["student"]["name"] == "Aarav Sharma"

    bad = execute_tool("lookup_student", {"registration_number": "REG2021099"})
    assert bad["status"] == "success"
    assert bad["data"]["verified"] is False
    assert bad["data"]["student"] is None


def test_search_policy_tool_returns_cited_chunks():
    outcome = execute_tool("search_policy", {"category": "Fees", "query": "payment pending portal receipt", "k": 2})
    assert outcome["status"] == "success"
    assert outcome["data"]["grounded"] is True
    assert all("source" in c and "text" in c for c in outcome["data"]["chunks"])


def test_write_draft_and_escalate_tools_flow(auth_headers):
    inquiry = run_inquiry(_row("MK-007"))
    drafted = execute_tool(
        "write_draft",
        {
            "email_id": inquiry.email_id,
            "body": "Dear Student, please share the exam portal screenshot.",
            "citations": [{"source": "examination_policy.md#results-result-queries", "text": "Wait 48 hours..."}],
        },
    )
    assert drafted["status"] == "success"
    assert drafted["data"]["status"] == "pending"

    escalated = execute_tool("escalate_inquiry", {"email_id": inquiry.email_id, "reason": "tool test"})
    assert escalated["status"] == "success"
    assert escalated["data"]["status"] == "escalated"

    detail = client.get(f"/api/inquiries/{inquiry.id}", headers=auth_headers).json()
    assert detail["status"] == "escalated"


def test_approval_still_requires_the_human_endpoint(auth_headers):
    inquiry = run_inquiry(_row("MK-012"))
    db = SessionLocal()
    try:
        draft = db.query(Draft).filter(Draft.inquiry_id == inquiry.id).first()
        draft_id = draft.id
    finally:
        db.close()

    approve = client.post(f"/api/drafts/{draft_id}/approve", headers=auth_headers)
    assert approve.status_code == 200 and approve.json()["status"] == "sent"
    again = client.post(f"/api/drafts/{draft_id}/approve", headers=auth_headers)
    assert again.status_code == 409
