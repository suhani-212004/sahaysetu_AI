from datetime import datetime
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

InquiryCategory = Literal[
    "Admission",
    "Attendance",
    "Certificate",
    "Duplicate",
    "Examination",
    "Fees",
    "General",
    "Irrelevant",
    "Scholarship",
]
UrgencyLevel = Literal["Low", "Normal", "High"]

_EMAIL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,64}$")


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        cleaned = v.strip()
        if not _USERNAME_RE.match(cleaned):
            raise ValueError("Invalid username format")
        return cleaned


class InboxSyncRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email_ids: list[str] | None = Field(default=None, max_length=100)
    limit: int = Field(default=5, ge=1, le=100)

    @field_validator("email_ids")
    @classmethod
    def validate_email_ids(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        cleaned: list[str] = []
        for item in v:
            eid = item.strip()
            if not _EMAIL_ID_RE.match(eid):
                raise ValueError(f"Invalid email_id format: {item!r}")
            cleaned.append(eid)
        return cleaned


class ClassificationResult(BaseModel):
    """Structured output the LLM layer must produce for every email."""

    category: InquiryCategory
    intent: str = Field(min_length=1, max_length=300)
    student_name: str | None = Field(default=None, max_length=120)
    registration_number: str | None = Field(default=None, max_length=40)
    urgency: UrgencyLevel = "Normal"
    missing_information: list[str] = Field(default_factory=list, max_length=20)
    requires_human_review: bool = True

    @field_validator("category", "urgency", mode="before")
    @classmethod
    def normalize_enum_casing(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().title()
        return v


class RetrievedChunk(BaseModel):
    source: str
    text: str


class DraftCandidate(BaseModel):
    body: str
    citations: list[dict] = Field(default_factory=list)


class StudentRecord(BaseModel):
    registration_number: str
    name: str
    email: str


class DraftUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: str = Field(min_length=1, max_length=20000)

    @field_validator("body")
    @classmethod
    def strip_check(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Draft body cannot be blank")
        return v.strip()


class ManualDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: str = Field(min_length=1, max_length=20000)

    @field_validator("body")
    @classmethod
    def strip_check(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Draft body cannot be blank")
        return v.strip()


class ActionNoteRequest(BaseModel):
    """Optional note body for approve/reject/escalate; reviewer comes from login."""

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)


class InquiryOut(BaseModel):
    id: int
    email_id: str
    subject: str
    body: str
    sender_email: str
    category: str | None
    intent: str | None
    student_name: str | None
    registration_number: str | None
    urgency: str | None
    missing_information: list | None
    requires_human_review: bool
    duplicate: bool
    status: str
    stage_timings_ms: dict | None
    thread_id: str | None
    gmail_message_id: str | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DraftOut(BaseModel):
    id: int
    inquiry_id: int
    email_id: str
    inquiry_subject: str
    inquiry_body: str
    recipient: str
    body: str
    citations: list | None
    status: str
    version: int
    reviewed_by: str | None

    model_config = ConfigDict(from_attributes=True)


class AnalyticsOut(BaseModel):
    total_inquiries: int
    total_drafts: int
    drafts_pending: int
    drafts_approved: int
    drafts_rejected: int
    drafts_escalated: int
    drafts_sent: int
    avg_total_latency_ms: float
    p95_total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_estimated_cost: float
    llm_error_count: int
