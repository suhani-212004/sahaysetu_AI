"""Deterministic offline stub implementing BaseLLMClient.

Uses keyword rules so tests, CI, and offline demos run deterministically with
no API key. Switch to live inference via LLM_PROVIDER=groq (groq_client.py).
"""

from __future__ import annotations

import re

from app.llm.base import BaseLLMClient
from app.schemas import ClassificationResult, DraftCandidate

CATEGORIES = [
    # Order matters for mixed emails: fees/attendance before certificate/exam
    # so multi-request emails (fee + admit card, leave + certificate) resolve
    # to the actionable primary category.
    ("Fees", ["fee", "fees", "payment", "receipt", "reciept", "concession"]),
    ("Attendance", ["attendance", "leave", "condonation", "absence"]),
    ("Certificate", ["bonafide", "certificate", "noc", "transcript", "migration"]),
    ("Examination", ["exam", "admit card", "hall ticket", "result", "revaluation", "exam form", "seating"]),
    ("Scholarship", ["scholarship"]),
    ("Admission", ["admission", "document verification", "verification"]),
]

ESCALATE_IF = ["approve my scholarship", "concession", "never cleaned", "poor condition", "really bad service", "nobody is replying", "unacceptable", "pls help", "fix it", "printed as"]

NAME_RE = re.compile(r"(?:[Ii]\s+am|[Mm]y\s+name\s+is|[Rr]egards,?\s*)\s*([A-Z][a-z]+\s+[A-Z][a-z]+)")
REG_RE = re.compile(r"REG\d{4,}", re.IGNORECASE)


class StubLLMClient(BaseLLMClient):
    model_name = "stub-local"

    def __init__(self) -> None:
        self._usage: list[dict] = []

    def _log(self, operation: str) -> None:
        self._usage.append(
            {"operation": operation, "input_tokens": 0, "output_tokens": 0, "status": "ok", "error_message": None}
        )

    def classify_and_extract(self, subject: str, body: str, sender_email: str) -> ClassificationResult:
        self._log("classify_and_extract")
        text = f"{subject} {body}".lower()

        if "join our paid internship" in body.lower() or sender_email.endswith("external-jobs.info"):
            category = "Irrelevant"
        else:
            # Score by number of distinct keyword hits (ties keep priority order)
            # so a single incidental mention of "fee" in a long certificate email
            # does not override multiple certificate/transcript keywords.
            scores = [
                (sum(1 for w in words if w in text), -idx, c)
                for idx, (c, words) in enumerate(CATEGORIES)
            ]
            best_hits, _, best_cat = max(scores)
            category = best_cat if best_hits > 0 else "General"

        reg = REG_RE.search(body) or REG_RE.search(subject)
        name_match = NAME_RE.search(body)
        name = name_match.group(1) if name_match else None

        urgency = "High" if "urgent" in text or "asap" in text or "today itself" in text else "Normal"

        missing: list[str] = []
        if not reg:
            missing.append("Registration number")
        if category == "Fees" and "transaction" not in text and "payment" in text:
            missing.append("Payment transaction reference")
        if category == "Certificate" and not reg:
            missing.append("Purpose of the certificate")

        review = False  # only consequential mail needs a human; spam is discarded

        return ClassificationResult(
            category=category,
            intent=f"{category} inquiry",
            student_name=name,
            registration_number=reg.group(0).upper() if reg else None,
            urgency=urgency,
            missing_information=missing,
            requires_human_review=review,
        )

    def generate_draft(
        self,
        classification: ClassificationResult,
        student_name: str | None,
        policy_chunks: list[tuple[str, str]],
    ) -> DraftCandidate:
        self._log("generate_draft")
        greeting = f"Dear {student_name}," if student_name else "Dear Student,"
        missing = classification.missing_information

        if classification.category == "Irrelevant":
            body = (
                f"{greeting}\n\nThis inbox handles student inquiries only. Your message was "
                "not identified as a student inquiry and will not be answered.\n\n"
                "Student Support Office"
            )
            return DraftCandidate(body=body, citations=[])

        if not policy_chunks:
            body = (
                f"{greeting}\n\nThank you for writing about {classification.intent}. "
                "We could not locate the exact policy for your request. "
                + (f"To proceed, please share: {', '.join(missing)}.\n\n" if missing else "")
                + "A staff member will revert shortly.\n\nStudent Support Office"
            )
            return DraftCandidate(body=body, citations=[])

        evidence = "\n".join(f"- {src}: {text.strip()}" for src, text in policy_chunks)
        ask = f"\nPlease share the following so we can proceed quickly: {', '.join(missing)}.\n" if missing else "\n"
        body = (
            f"{greeting}\n\nThank you for writing about {classification.intent}. "
            f"As per the applicable college policy:\n\n{evidence}\n{ask}\n"
            "If you need anything else, reply to this email.\n\nStudent Support Office"
        )

        return DraftCandidate(
            body=body,
            citations=[{"source": src, "text": text} for src, text in policy_chunks],
        )

    def usage(self) -> list[dict]:
        drained, self._usage = self._usage, []
        return drained
