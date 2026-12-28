from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.db import get_db
from app.models import AuditLog, Draft, Inquiry
from app.schemas import ActionNoteRequest, DraftUpdate

router = APIRouter(
    prefix="/api/drafts",
    tags=["drafts"],
    dependencies=[Depends(require_admin)],
)


def _load(db: Session, draft_id: int) -> tuple[Draft, Inquiry]:
    draft = db.get(Draft, draft_id)
    if not draft:
        raise HTTPException(404, "Draft not found")
    inquiry = db.get(Inquiry, draft.inquiry_id)
    if not inquiry:
        raise HTTPException(404, "Inquiry not found")
    from app.tools.functions import lock_open_inquiry
    if not lock_open_inquiry(db, inquiry.id):
        raise HTTPException(409, "Inquiry closed or delivery in progress")
    db.refresh(draft)
    db.refresh(inquiry)
    return draft, inquiry


@router.patch("/{draft_id}")
def edit_draft(
    draft_id: int,
    payload: DraftUpdate,
    admin: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Authenticated administrator edits a draft before deciding."""
    draft, inquiry = _load(db, draft_id)
    if draft.status == "sent" or inquiry.status == "sent":
        raise HTTPException(409, "Draft already sent; cannot edit")
    if draft.status == "rejected" or inquiry.status == "rejected":
        raise HTTPException(409, "Draft rejected; cannot edit")
    draft.body = payload.body
    draft.version += 1
    db.add(
        AuditLog(
            inquiry_id=inquiry.email_id,
            actor=admin,
            action="edited",
            detail={"version": draft.version},
        )
    )
    db.commit()
    return {"draft_id": draft.id, "version": draft.version, "status": draft.status}


@router.post("/{draft_id}/approve")
def approve(
    draft_id: int,
    _payload: ActionNoteRequest | None = Body(default=None),
    reviewer: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Core human-in-the-loop guardrail: nothing is sent without this call.

    Reviewer identity always comes from the authenticated admin login, never
    from request JSON. Duplicate sends are refused both at the draft and
    inquiry levels.
    """
    draft, inquiry = _load(db, draft_id)
    if draft.status == "sent" or inquiry.status == "sent":
        raise HTTPException(409, "Duplicate-send protection: reply already sent")
    if draft.status == "rejected" or inquiry.status == "rejected":
        raise HTTPException(409, "Inquiry or draft was rejected; cannot send")

    from app.tools.functions import approve_and_send_draft

    outcome = approve_and_send_draft(draft_id=draft_id, reviewer=reviewer, db=db)
    if outcome["status"] != "success":
        raise HTTPException(409, outcome.get("message", "Approval failed"))
    data = outcome["data"]
    return {
        "draft_id": data["draft_id"],
        "status": "sent",
        "message_id": data["message_id"],
        "reviewed_by": reviewer,
    }


@router.post("/{draft_id}/reject")
def reject(
    draft_id: int,
    payload: ActionNoteRequest | None = Body(default=None),
    reviewer: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    draft, inquiry = _load(db, draft_id)
    if draft.status == "sent" or inquiry.status == "sent":
        raise HTTPException(409, "Already sent; rejection not possible")
    draft.status = "rejected"
    draft.reviewed_by = reviewer
    inquiry.status = "rejected"
    detail = {"reason": payload.reason} if (payload and payload.reason) else None
    db.add(AuditLog(inquiry_id=inquiry.email_id, actor=reviewer, action="rejected", detail=detail))
    db.commit()
    return {"draft_id": draft.id, "status": "rejected", "sent": False, "reviewed_by": reviewer}


@router.post("/{draft_id}/escalate")
def escalate(
    draft_id: int,
    payload: ActionNoteRequest | None = Body(default=None),
    reviewer: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    draft, inquiry = _load(db, draft_id)
    if draft.status == "sent":
        raise HTTPException(409, "Already sent")
    if inquiry.status == "sent":
        raise HTTPException(409, "Inquiry already answered and sent")
    draft.status = "escalated"
    draft.reviewed_by = reviewer
    inquiry.status = "escalated"
    inquiry.requires_human_review = True
    detail = {"reason": payload.reason} if (payload and payload.reason) else None
    db.add(AuditLog(inquiry_id=inquiry.email_id, actor=reviewer, action="escalated", detail=detail))
    db.commit()
    return {"draft_id": draft.id, "status": "escalated", "reviewed_by": reviewer}
