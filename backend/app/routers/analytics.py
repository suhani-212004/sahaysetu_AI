from collections import defaultdict
from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.config import settings
from app.db import get_db
from app.models import AiUsageLog, AuditLog, Draft, Inquiry
from app.schemas import AnalyticsOut

router = APIRouter(
    prefix="/api/analytics",
    tags=["analytics"],
    dependencies=[Depends(require_admin)],
)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(0.95 * (len(values) + 1)) - 1))
    return values[idx]


@router.get("/summary", response_model=AnalyticsOut)
def summary(db: Session = Depends(get_db)):
    inquiries = db.query(Inquiry).all()
    drafts = db.query(Draft).all()
    usage = db.query(AiUsageLog).all()

    totals = [sum((i.stage_timings_ms or {}).values()) for i in inquiries if i.stage_timings_ms]
    status_counts = {d.status: 0 for d in drafts}
    for d in drafts:
        status_counts[d.status] = status_counts.get(d.status, 0) + 1

    in_tok = sum(u.input_tokens for u in usage)
    out_tok = sum(u.output_tokens for u in usage)
    cost = (in_tok * settings.COST_PER_MTOK_INPUT + out_tok * settings.COST_PER_MTOK_OUTPUT) / 1_000_000

    return AnalyticsOut(
        total_inquiries=len(inquiries),
        total_drafts=len(drafts),
        drafts_pending=status_counts.get("pending", 0),
        drafts_approved=status_counts.get("approved", 0),
        drafts_rejected=status_counts.get("rejected", 0),
        drafts_escalated=status_counts.get("escalated", 0),
        drafts_sent=status_counts.get("sent", 0),
        avg_total_latency_ms=(sum(totals) / len(totals)) if totals else 0.0,
        p95_total_latency_ms=_p95([float(t) for t in totals]),
        total_input_tokens=in_tok,
        total_output_tokens=out_tok,
        total_estimated_cost=round(cost, 6),
        llm_error_count=sum(1 for u in usage if u.status == "error"),
    )


@router.get("/audit")
def audit_trail(db: Session = Depends(get_db)):
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(200).all()
    return [
        {
            "id": r.id,
            "inquiry_id": r.inquiry_id,
            "actor": r.actor,
            "action": r.action,
            "detail": r.detail,
            "created_at": r.created_at.isoformat() if isinstance(r.created_at, datetime) else r.created_at,
        }
        for r in rows
    ]


STUDENT_DOMAIN = "@student.moderncampus.edu"


def _is_college_student(email: str) -> bool:
    """True when the sender is a registered institutional address."""
    return bool(email and email.lower().endswith(STUDENT_DOMAIN))


@router.get("/mail-split")
def mail_split(db: Session = Depends(get_db)):
    """
    Divide all ingested inquiries into:
      - college_student: verified @student.moderncampus.edu sender
      - external: anyone else (non-student, unknown, unverified)
    Returns counts + a breakdown by category for each bucket.
    """
    inquiries = db.query(Inquiry).all()

    student, external = [], []
    for inq in inquiries:
        (student if _is_college_student(inq.sender_email or "") else external).append(inq)

    def _category_counts(rows: list[Inquiry]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for r in rows:
            counts[r.category or "Unknown"] += 1
        return dict(sorted(counts.items()))

    def _status_counts(rows: list[Inquiry]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for r in rows:
            counts[r.status] += 1
        return dict(counts)

    return {
        "college_student": {
            "total": len(student),
            "by_category": _category_counts(student),
            "by_status": _status_counts(student),
        },
        "external": {
            "total": len(external),
            "by_category": _category_counts(external),
            "by_status": _status_counts(external),
        },
        "grand_total": len(inquiries),
    }


@router.get("/daily-log")
def daily_log(db: Session = Depends(get_db)):
    """
    Per-day totals for the last 30 days.
    Returns a list of:
      { date, total, college_student, external, pending, sent, escalated }
    ordered newest-first.
    """
    inquiries = db.query(Inquiry).order_by(Inquiry.created_at.desc()).all()

    by_day: dict[str, dict] = defaultdict(lambda: {
        "total": 0, "college_student": 0, "external": 0,
        "pending": 0, "sent": 0, "escalated": 0, "rejected": 0,
    })
    for inq in inquiries:
        try:
            dt = inq.created_at
            if isinstance(dt, str):
                dt = datetime.fromisoformat(dt)
            day = dt.strftime("%Y-%m-%d") if dt else "unknown"
        except Exception:
            day = "unknown"
        d = by_day[day]
        d["total"] += 1
        if _is_college_student(inq.sender_email or ""):
            d["college_student"] += 1
        else:
            d["external"] += 1
        if inq.status in d:
            d[inq.status] += 1

    result = [{"date": k, **v} for k, v in sorted(by_day.items(), reverse=True)]
    return result[:30]


@router.get("/agent-activity")
def agent_activity(db: Session = Depends(get_db)):
    """
    Live agent work-queue: one row per inquiry showing whether the AI has
    processed it, what draft status it produced, and whether admin approval
    is still required.
    Returns newest-first, capped at 100 rows.
    """
    inquiries = db.query(Inquiry).order_by(Inquiry.id.desc()).limit(100).all()
    rows = []
    for inq in inquiries:
        draft = db.query(Draft).filter(Draft.inquiry_id == inq.id).order_by(Draft.id.desc()).first()
        total_ms = sum((inq.stage_timings_ms or {}).values())
        rows.append({
            "id": inq.id,
            "email_id": inq.email_id,
            "subject": inq.subject,
            "category": inq.category,
            "sender_email": inq.sender_email,
            "sender_type": "college_student" if _is_college_student(inq.sender_email or "") else "external",
            "inquiry_status": inq.status,
            "urgency": inq.urgency,
            "duplicate": inq.duplicate,
            "requires_human_review": inq.requires_human_review,
            "draft_status": draft.status if draft else None,
            "draft_id": draft.id if draft else None,
            "draft_reviewed_by": draft.reviewed_by if draft else None,
            "agent_processed": draft is not None,
            "approval_required": bool(
                (inq.requires_human_review and (not draft or draft.status in ("pending", "escalated")))
                or (inq.status == "escalated" and not draft)
            ),
            "total_latency_ms": total_ms,
            "created_at": inq.created_at.isoformat() if isinstance(inq.created_at, datetime) else str(inq.created_at),
        })
    return rows
