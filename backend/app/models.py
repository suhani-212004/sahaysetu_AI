from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Inquiry(Base):
    __tablename__ = "inquiries"
    __table_args__ = (
        CheckConstraint(
            "status IN ('processed', 'sent', 'escalated', 'rejected', 'discarded')",
            name="ck_inquiries_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email_id: Mapped[str] = mapped_column(String, unique=True, index=True)  # e.g. CF-001
    subject: Mapped[str] = mapped_column(Text, default="")
    body: Mapped[str] = mapped_column(Text, default="")
    sender_email: Mapped[str] = mapped_column(String, default="")

    # Filled by the AI pipeline.
    category: Mapped[str | None] = mapped_column(String)
    intent: Mapped[str | None] = mapped_column(String)
    student_name: Mapped[str | None] = mapped_column(String)
    registration_number: Mapped[str | None] = mapped_column(String)
    urgency: Mapped[str | None] = mapped_column(String)
    missing_information: Mapped[list | None] = mapped_column(JSON)
    requires_human_review: Mapped[bool] = mapped_column(Boolean, default=True)
    duplicate: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String, default="processed")  # processed | sent | escalated | rejected | discarded
    stage_timings_ms: Mapped[dict | None] = mapped_column(JSON)
    # Gmail passthrough so the approved reply can land in the student's thread.
    thread_id: Mapped[str | None] = mapped_column(String)
    gmail_message_id: Mapped[str | None] = mapped_column(String)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    drafts: Mapped[list["Draft"]] = relationship(back_populates="inquiry", cascade="all, delete-orphan")


class Draft(Base):
    __tablename__ = "drafts"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'escalated', 'sent')",
            name="ck_drafts_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inquiry_id: Mapped[int] = mapped_column(ForeignKey("inquiries.id"), index=True)
    body: Mapped[str] = mapped_column(Text)
    citations: Mapped[list | None] = mapped_column(JSON)  # policy chunks used as evidence
    status: Mapped[str] = mapped_column(String, default="pending")  # pending | approved | rejected | escalated | sent
    version: Mapped[int] = mapped_column(Integer, default=1)
    reviewed_by: Mapped[str | None] = mapped_column(String)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    inquiry: Mapped[Inquiry] = relationship(back_populates="drafts")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inquiry_id: Mapped[str] = mapped_column(String, index=True)
    actor: Mapped[str] = mapped_column(String, default="system")  # system | admin username
    action: Mapped[str] = mapped_column(String)  # ingested | drafted | edited | approved | rejected | escalated | sent
    detail: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AiUsageLog(Base):
    __tablename__ = "ai_usage_logs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('ok', 'error')",
            name="ck_ai_usage_logs_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inquiry_id: Mapped[str] = mapped_column(String, index=True)
    model_name: Mapped[str] = mapped_column(String, default="")
    operation: Mapped[str] = mapped_column(String)  # classify | extract | retrieve | draft | send | verify
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String, default="ok")  # ok | error
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
