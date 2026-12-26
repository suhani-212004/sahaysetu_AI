"""Step 1: functional tools (deterministic, database/roster-backed).

Every function is isolated, side-effect-light (audited writes only) and
returns a structured dictionary with status indicators, exactly like the
reference tools.py. The pipeline calls these functions instead of touching the
roster/retriever directly, so an agent loop and the fixed pipeline execute the
same code paths.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import update
from sqlalchemy.orm import Session
from app.tools.schemas import POLICY_CATEGORIES

from app.db import SessionLocal
from app.models import AuditLog, Draft, Inquiry
from app.services.student_lookup import RosterLookup


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _session(db: Session | None) -> tuple[Session, bool]:
    if db is not None:
        return db, False
    return SessionLocal(), True


def lookup_student(
    registration_number: str | None = None,
    email: str | None = None,
    name: str | None = None,
    db: Session | None = None,
) -> dict:
    """Step 1.1: Student verification action.

    Matches the claimed identity (registration number or institutional
    sender address) against the student roster / Sheets source. Never trusts
    a name printed in the email body alone.
    """
    record, problems = RosterLookup().match(registration_number, name, email)
    if record is None:
        return {
            "status": "success",  # lookup itself worked; identity unverified
            "data": {
                "verified": False,
                "student": None,
                "problems": problems or ["No matching roster record"],
                "checked_at": _now(),
            },
        }
    return {
        "status": "success",
        "data": {
            "verified": True,
            "student": {
                "registration_number": record.registration_number,
                "name": record.name,
                "email": record.email,
            },
            "problems": problems,
            "checked_at": _now(),
        },
    }


def _valid(value, limit):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


def _error(code="INVALID_ARGUMENTS", message="Invalid tool arguments"):
    return {"status":"error", "error_code":code, "message":message}


def lock_open_inquiry(session, inquiry_id):
    """Serialize writes across sibling drafts, including on SQLite."""
    locked = session.execute(
        update(Inquiry).where(Inquiry.id == inquiry_id, Inquiry.status.in_(("processed","escalated")))
        .values(status=Inquiry.status, updated_at=Inquiry.updated_at)
        .execution_options(synchronize_session=False)
    )
    return locked.rowcount == 1 and not session.query(Draft.id).filter(
        Draft.inquiry_id == inquiry_id, Draft.status.in_(("approved","sent"))
    ).first()


def search_policy(category: str, query: str, k: int = 2, db: Session | None = None) -> dict:
    """Only return verified retrieval results on the configured path."""
    from app.rag import get_retriever_with_meta
    if type(k) is not int or category not in POLICY_CATEGORIES or not isinstance(query, str):
        return _error()
    fallback_error = None
    chunks = []
    try:
        retriever, fallback_used, _ = get_retriever_with_meta()
        if fallback_used:
            fallback_error = "RetrieverUnavailable"
        else:
            chunks = retriever.retrieve(category, query, k=max(1, min(k, 5)))
    except Exception as exc:
        fallback_used = True
        fallback_error = type(exc).__name__
    return {
        "status": "success",
        "data": {
            "category": category,
            "chunks": [{"source": source, "text": text} for source, text in chunks],
            "chunk_count": len(chunks),
            "grounded": len(chunks) > 0 and not fallback_used,
            "fallback_used": fallback_used,
            "fallback_error": fallback_error,
            "note": (
                "Vector search unavailable; no evidence returned and inquiry flagged for review."
                if fallback_used
                else ("" if chunks else "No policy evidence retrieved; the draft must request clarification.")
            ),
        },
    }


def write_draft(
    email_id: str,
    body: str,
    citations: list[dict] | None = None,
    db: Session | None = None,
) -> dict:
    """Step 1.3: Draft persistence action.

    Stores a reply draft for an existing inquiry as version 1 'pending' (or
    'escalated' when the inquiry is escalated). Does NOT send anything.
    """
    if not _valid(email_id, 256) or not _valid(body, 20000):
        return _error()
    if citations is not None and (
        not isinstance(citations, list) or len(citations) > 10 or any(
            not isinstance(c, dict) or set(c) != {"source","text"}
            or not _valid(c["source"],512) or not _valid(c["text"],4000) for c in citations
        )
    ):
        return _error()
    session, own = _session(db)
    try:
        clean_email_id = email_id.strip()
        clean_body = body.strip()
        inquiry = session.query(Inquiry).filter(Inquiry.email_id == clean_email_id).first()
        if not inquiry:
            return {
                "status": "error",
                "error_code": "INQUIRY_NOT_FOUND",
                "message": f"Inquiry '{clean_email_id}' was not found. Process the email first.",
            }
        if inquiry.status in ("sent", "rejected"):
            return {
                "status": "error",
                "error_code": "INQUIRY_CLOSED",
                "message": f"Inquiry '{clean_email_id}' is already {inquiry.status}; cannot write a new draft.",
            }
        if not lock_open_inquiry(session, inquiry.id):
            return _error("INQUIRY_CLOSED","Inquiry closed or approval in progress")
        draft = Draft(
            inquiry_id=inquiry.id,
            body=clean_body,
            citations=citations or [],
            status="escalated" if inquiry.status == "escalated" else "pending",
            version=1,
        )
        session.add(draft)
        session.add(AuditLog(inquiry_id=inquiry.email_id, action="drafted", detail={"via": "tool"}))
        session.commit()
        return {
            "status": "success",
            "data": {
                "draft_id": draft.id,
                "email_id": inquiry.email_id,
                "status": draft.status,
                "version": draft.version,
                "message": "Draft stored and queued for administrator review.",
            },
        }
    finally:
        if own:
            session.close()


def escalate_inquiry(email_id: str, reason: str, db: Session | None = None) -> dict:
    """Step 1.4: Escalation action.

    Routes an inquiry to authorised staff and records the reason in the audit
    trail. Used for unmatched identities, decision-seeking requests, missing
    policy evidence and detected prompt injection.
    """
    if not _valid(email_id,256) or not _valid(reason,500):
        return _error()
    session, own = _session(db)
    try:
        clean_email_id = email_id.strip()
        clean_reason = reason.strip()
        inquiry = session.query(Inquiry).filter(Inquiry.email_id == clean_email_id).first()
        if not inquiry:
            return {
                "status": "error",
                "error_code": "INQUIRY_NOT_FOUND",
                "message": f"Inquiry '{clean_email_id}' was not found.",
            }
        if inquiry.status == "sent":
            return {
                "status": "error",
                "error_code": "ALREADY_SENT",
                "message": f"Inquiry '{clean_email_id}' was already answered and sent.",
            }
        if inquiry.status == "rejected":
            return {
                "status": "error",
                "error_code": "INQUIRY_REJECTED",
                "message": f"Inquiry '{clean_email_id}' was already rejected and cannot be reopened.",
            }
        if not lock_open_inquiry(session, inquiry.id):
            return _error("INQUIRY_CLOSED","Inquiry closed or approval in progress")
        inquiry.status = "escalated"
        inquiry.requires_human_review = True
        session.add(
            AuditLog(inquiry_id=inquiry.email_id, action="escalated", detail={"reason": clean_reason})
        )
        session.commit()
        return {
            "status": "success",
            "data": {"email_id": inquiry.email_id, "status": "escalated", "reason": clean_reason},
        }
    finally:
        if own:
            session.close()


def approve_and_send_draft(draft_id: int, reviewer: str, db: Session | None = None) -> dict:
    """HUMAN-ONLY action: approve an administrator-reviewed draft and send it.

    Not listed in TOOLS_SCHEMA and rejected by execute_tool(); invoked solely
    by POST /api/drafts/{id}/approve. Duplicate sends are refused, matching
    the reference's duplicate-refund protection.
    """
    if not _valid(reviewer,256):
        return _error()
    clean_reviewer = reviewer.strip()
    session, own = _session(db)
    try:
        from app.services.pipeline import send_draft

        draft = session.get(Draft, draft_id)
        if not draft:
            return {
                "status": "error",
                "error_code": "DRAFT_NOT_FOUND",
                "message": f"Draft '{draft_id}' was not found.",
            }
        if draft.status == "sent":
            return {
                "status": "error",
                "error_code": "ALREADY_SENT",
                "message": "Duplicate-send protection: this reply was already dispatched.",
            }
        if draft.status == "rejected":
            return {
                "status": "error",
                "error_code": "DRAFT_REJECTED",
                "message": "This draft was rejected; nothing can be sent.",
            }
        inquiry = session.get(Inquiry, draft.inquiry_id)
        if not inquiry:
            return {
                "status": "error",
                "error_code": "INQUIRY_NOT_FOUND",
                "message": f"Inquiry '{draft.inquiry_id}' was not found.",
            }
        if inquiry.status == "sent":
            return {
                "status": "error",
                "error_code": "ALREADY_SENT",
                "message": "Duplicate-send protection: this inquiry was already answered through another draft.",
            }
        if inquiry.status == "rejected":
            return {
                "status": "error",
                "error_code": "INQUIRY_REJECTED",
                "message": "This inquiry was rejected; nothing can be sent.",
            }
        if not lock_open_inquiry(session, inquiry.id):
            return _error("ALREADY_SENT","Inquiry closed or delivery in progress")
        claim = session.execute(
            update(Draft).where(
                Draft.id == draft_id, Draft.version == draft.version,
                Draft.status.in_(("pending","escalated")),
            ).values(status="approved", reviewed_by=clean_reviewer,
                     reviewed_at=datetime.now(timezone.utc))
        )
        if claim.rowcount != 1:
            session.rollback()
            return _error("DRAFT_CONFLICT","Draft changed or already claimed")
        session.add(AuditLog(inquiry_id=inquiry.email_id, actor=clean_reviewer, action="approved",
                             detail={"version": draft.version}))
        session.commit()
        try:
            message_id = send_draft(session, inquiry, draft, clean_reviewer)
        except Exception as exc:
            session.rollback()
            session.refresh(draft)
            session.refresh(inquiry)
            if draft.status == "approved" and inquiry.status != "sent":
                # Keep the delivery claim until an operator reconciles the provider.
                inquiry.status = "escalated"
                inquiry.requires_human_review = True
                session.add(AuditLog(inquiry_id=inquiry.email_id, actor=clean_reviewer,
                                     action="send_failed", detail={"draft_id":draft_id,
                                     "error":type(exc).__name__}))
                session.commit()
            return _error("SEND_FAILED","Delivery uncertain. Verify provider status before retrying.")
        return {
            "status": "success",
            "data": {"draft_id": draft.id, "status": "sent", "message_id": message_id},
        }
    finally:
        if own:
            session.close()
