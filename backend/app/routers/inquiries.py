import logging

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.config import settings
from app.db import get_db
from app.models import AiUsageLog, AuditLog, Draft, Inquiry
from app.rate_limit import SlidingWindowRateLimiter, get_client_ip
from app.schemas import ActionNoteRequest, InboxSyncRequest, InquiryOut, ManualDraftRequest
from app.services.pipeline import load_eval_dataset, run_inquiry

logger = logging.getLogger("collegeflow.inquiries")

router = APIRouter(
    prefix="/api",
    tags=["inquiries"],
    dependencies=[Depends(require_admin)],
)
sync_limiter = SlidingWindowRateLimiter(max_requests=settings.RATE_LIMIT_SYNC_PER_MIN, window_seconds=60.0)


@router.post("/inbox/sync")
def sync_inbox(
    req: InboxSyncRequest,
    request: Request,
    admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Ingest emails and run the full pipeline.

    Gmail messages are marked UNREAD-removed ONLY after run_inquiry() succeeds
    and commits, so transient failures never lose an email.
    """
    client_ip = get_client_ip(request, settings.TRUST_PROXY_HEADERS)
    allowed, retry_after = sync_limiter.allow(f"sync:{admin}:{client_ip}")
    if not allowed:
        raise HTTPException(
            429,
            f"Sync rate limit exceeded. Retry after {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )

    existing = {i.email_id for i in db.query(Inquiry.email_id).all()}
    gmail_service = None

    if settings.GMAIL_ENABLED:
        from app.integrations.gmail_auth import build_service
        from app.integrations.gmail_fetch import fetch_new_inquiries

        gmail_service = build_service()
        rows = fetch_new_inquiries(max_results=req.limit, service=gmail_service)
        rows = [r for r in rows if r["email_id"] not in existing]
    else:
        rows = load_eval_dataset()
        if req.email_ids:
            rows = [r for r in rows if r["email_id"] in set(req.email_ids)]
        else:
            rows = [r for r in rows if r["email_id"] not in existing][: req.limit]

    processed = []
    failed = []
    for row in rows:
        try:
            inquiry = run_inquiry(row, db=db)
        except Exception as exc:
            db.rollback()
            logger.exception("Failed processing inquiry %s: %s", row.get("email_id"), exc)
            failed.append({"email_id": row.get("email_id"), "error": "Processing failed"})
            continue

        # Fix 6: mark Gmail message read ONLY AFTER run_inquiry succeeded.
        if gmail_service is not None and row.get("gmail_uid"):
            from app.integrations.gmail_fetch import mark_processed

            try:
                mark_processed(gmail_service, row["gmail_uid"])
            except Exception as exc:
                logger.warning("Failed marking Gmail message %s as read: %s", row["gmail_uid"], exc)

        processed.append(
            {
                "email_id": inquiry.email_id,
                "category": inquiry.category,
                "status": inquiry.status,
                "duplicate": inquiry.duplicate,
            }
        )
    return {"ingested": len(processed), "failed": len(failed), "results": processed, "errors": failed}


@router.get("/inquiries", response_model=list[InquiryOut])
def list_inquiries(db: Session = Depends(get_db)):
    return db.query(Inquiry).order_by(Inquiry.id.desc()).all()


@router.get("/inquiries/{inquiry_id}")
def get_inquiry(inquiry_id: int, db: Session = Depends(get_db)):
    inquiry = db.get(Inquiry, inquiry_id)
    if not inquiry:
        raise HTTPException(404, "Inquiry not found")
    drafts = db.query(Draft).filter(Draft.inquiry_id == inquiry.id).order_by(Draft.id.desc()).all()
    usage = db.query(AiUsageLog).filter(AiUsageLog.inquiry_id == inquiry.email_id).all()
    audits = db.query(AuditLog).filter(AuditLog.inquiry_id == inquiry.email_id).order_by(AuditLog.id.desc()).limit(25).all()
    return {
        **InquiryOut.model_validate(inquiry).model_dump(mode="json"),
        "drafts": [
            {
                "id": d.id,
                "body": d.body,
                "citations": d.citations,
                "status": d.status,
                "version": d.version,
                "reviewed_by": d.reviewed_by,
            }
            for d in drafts
        ],
        "usage": [
            {
                "operation": u.operation,
                "model_name": u.model_name,
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                "latency_ms": u.latency_ms,
                "status": u.status,
            }
            for u in usage
        ],
        "audit_logs": [
            {
                "id": a.id,
                "actor": a.actor,
                "action": a.action,
                "detail": a.detail,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in audits
        ],
        "recipient": inquiry.sender_email,
    }


@router.post("/inquiries/{inquiry_id}/manual-draft")
def create_manual_draft(
    inquiry_id: int,
    payload: ManualDraftRequest,
    admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Allows staff to compose a draft on an escalated inquiry that has no AI draft."""
    inquiry = db.get(Inquiry, inquiry_id)
    if not inquiry:
        raise HTTPException(404, "Inquiry not found")
    if inquiry.status in ("sent", "rejected"):
        raise HTTPException(409, f"Inquiry is already {inquiry.status}; cannot create draft")

    draft = Draft(
        inquiry_id=inquiry.id,
        body=payload.body,
        citations=[],
        status="pending",
        version=1,
        reviewed_by=admin,
    )
    db.add(draft)
    inquiry.requires_human_review = True
    db.add(AuditLog(inquiry_id=inquiry.email_id, actor=admin, action="manual_draft_created"))
    db.commit()
    db.refresh(draft)
    return {"draft_id": draft.id, "status": draft.status, "version": draft.version}


@router.post("/inquiries/{inquiry_id}/escalate")
def escalate_inquiry_route(
    inquiry_id: int,
    payload: ActionNoteRequest | None = Body(default=None),
    admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    inquiry = db.get(Inquiry, inquiry_id)
    if not inquiry:
        raise HTTPException(404, "Inquiry not found")
    if inquiry.status == "sent":
        raise HTTPException(409, "Already sent")
    inquiry.status = "escalated"
    inquiry.requires_human_review = True
    detail = {"reason": payload.reason} if (payload and payload.reason) else None
    db.add(AuditLog(inquiry_id=inquiry.email_id, actor=admin, action="escalated", detail=detail))
    db.commit()
    return {"inquiry_id": inquiry.id, "status": "escalated", "reviewed_by": admin}


@router.post("/inquiries/{inquiry_id}/reject")
def reject_inquiry_route(
    inquiry_id: int,
    payload: ActionNoteRequest | None = Body(default=None),
    admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    inquiry = db.get(Inquiry, inquiry_id)
    if not inquiry:
        raise HTTPException(404, "Inquiry not found")
    if inquiry.status == "sent":
        raise HTTPException(409, "Already sent; rejection not possible")
    inquiry.status = "rejected"
    detail = {"reason": payload.reason} if (payload and payload.reason) else None
    db.add(AuditLog(inquiry_id=inquiry.email_id, actor=admin, action="rejected", detail=detail))
    db.commit()
    return {"inquiry_id": inquiry.id, "status": "rejected", "sent": False, "reviewed_by": admin}
