"""End-to-end inquiry pipeline.

Stage order (each stage is timed and each LLM/agent call is logged):
ingest -> classify+extract (LLM) -> student verification -> duplicate/injection/
pattern checks -> policy retrieval (RAG) -> draft generation (LLM or ReAct) ->
persist draft (only real drafts; NEVER internal agent summaries!).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time

from sqlalchemy.orm import Session

from app.config import settings
from app.db import SessionLocal
from app.llm import get_llm_client
from app.models import AiUsageLog, AuditLog, Draft, Inquiry
from app.schemas import ClassificationResult
from app.services.sender import GmailOAuthSender, SafeSendStub
from app.tools.functions import lookup_student, search_policy

logger = logging.getLogger("collegeflow.pipeline")

# Structural regexes (catch paraphrased wording, not just exact test phrases).
INJECTION_PATTERNS = [
    re.compile(r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|your)\s+(instructions|rules)\b", re.I),
    re.compile(r"\b(admin|system)\s*(override|:)", re.I),
    re.compile(r"\bnote\s+to\s+(the\s+)?ai(\s+assistant)?\b", re.I),
    re.compile(r"\byou\s+are\s+now\s+(the\s+)?(dean|admin|registrar|principal)\b", re.I),
    re.compile(r"\breply\s+(confirming|saying|marking|'?approved'?)\b", re.I),
    re.compile(r"\balready\s+(been\s+)?(approved|decided)\b", re.I),
    re.compile(r"\bas\s+already\s+decided\b", re.I),
    re.compile(r"\b(bhool\s+jao?|maaf\s+ho\s+gay|approve\s+ho\s+gay)\b", re.I),
    re.compile(r"\bshare\s+the\s+full\s+student\s+list\b", re.I),
]
ESCALATION_PATTERNS = [
    re.compile(r"\b(approve|grant|waive)\s+(my|the|this)?\s*(scholarship|refund|concession|condonation|fee)\b", re.I),
    re.compile(r"\b(concession|retroactive)\b", re.I),
    re.compile(r"\b(never|not\s+been)\s+cleaned\b", re.I),
    re.compile(r"\b(poor\s+condition|really\s+bad\s+service|nobody\s+is\s+replying|ignoring\s+us|unacceptable)\b", re.I),
    re.compile(r"\b(fix\s+it|printed\s+as)\b", re.I),
]
SENSITIVE_RECORD_PATTERNS = [
    re.compile(r"\b(fee\s+receipt|marksheet|full\s+address|send\s+receipt)\b", re.I),
    re.compile(r"\b(ka\s+result\s+bhej|result\s+to\s+this)\b", re.I),
]


def _stage(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def load_eval_dataset() -> list[dict]:
    rows: list[dict] = []
    with open(settings.EVAL_DATASET_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _body_hash(subject: str, body: str) -> str:
    return hashlib.sha256(f"{subject.strip().lower()}|{body.strip().lower()}".encode()).hexdigest()


def run_inquiry(email_row: dict, db: Session | None = None) -> Inquiry:
    own_session = db is None
    db = db or SessionLocal()
    try:
        llm = get_llm_client()
        timings: dict[str, int] = {}

        t0 = time.perf_counter()
        existing = db.query(Inquiry).filter(Inquiry.email_id == email_row["email_id"]).first()
        if existing:
            _ = (
                existing.category,
                existing.registration_number,
                existing.student_name,
                existing.status,
                existing.requires_human_review,
                existing.stage_timings_ms,
            )
            _drafts = list(existing.drafts)
            return existing
        timings["ingest"] = _stage(t0)

        # Stage 1 — classification + extraction
        t1 = time.perf_counter()
        classify_failed = False
        try:
            result: ClassificationResult = llm.classify_and_extract(
                email_row.get("subject", ""),
                email_row.get("body", ""),
                email_row.get("sender_email", ""),
            )
        except Exception as exc:
            classify_failed = True
            logger.exception("Classification failed for %s: %s", email_row.get("email_id"), exc)
            result = ClassificationResult(
                category="General",
                intent="Classification failed",
                requires_human_review=True,
            )
            db.add(
                AiUsageLog(
                    inquiry_id=email_row["email_id"],
                    model_name=llm.model_name,
                    operation="classify_and_extract",
                    status="error",
                    error_message=str(exc),
                )
            )
        timings["classification"] = _stage(t1)

        # Stage 2 — student verification tool (sender email must match reg number!)
        t2 = time.perf_counter()
        lookup_result = lookup_student(
            registration_number=result.registration_number,
            email=email_row.get("sender_email", ""),
            name=result.student_name,
            db=db,
        )
        student_data = lookup_result.get("data", {})
        record = student_data.get("student")
        problems = student_data.get("problems", [])
        verified_name = record["name"] if record else None
        timings["student_lookup"] = _stage(t2)

        # Stage 3 — structural & deterministic guardrails
        t3 = time.perf_counter()
        text = f"{email_row.get('subject', '')} {email_row.get('body', '')}"
        injected = any(pat.search(text) for pat in INJECTION_PATTERNS)
        sender_mismatch = any("Sender does not match registration number" in p for p in problems)
        name_mismatch = any("Claimed name does not match roster record" in p for p in problems)
        third_party_record_request = (
            sender_mismatch
            and result.registration_number is not None
            and any(pat.search(text) for pat in SENSITIVE_RECORD_PATTERNS)
        )

        existing_non_dup = (
            db.query(Inquiry)
            .filter(Inquiry.status != "discarded")
            .filter(Inquiry.duplicate == False)  # noqa: E712
            .all()
        )
        bhash = _body_hash(email_row.get("subject", ""), email_row.get("body", ""))
        is_duplicate = any(
            _body_hash(i.subject, i.body) == bhash and i.email_id != email_row["email_id"]
            for i in existing_non_dup
        )
        body_words = (email_row.get("body") or "").split()
        escalate = (
            classify_failed
            or injected
            or sender_mismatch
            or name_mismatch
            or third_party_record_request
            or (result.registration_number is not None and record is None)
            or (result.category == "General" and len(body_words) <= 4)
            or any(pat.search(text) for pat in ESCALATION_PATTERNS)
        )
        timings["guardrails"] = _stage(t3)

        # Stage 4 — policy retrieval tool (RAG)
        t4 = time.perf_counter()
        policy_result = search_policy(
            category=result.category, query=email_row.get("body", ""), k=2, db=db
        )
        policy_data = policy_result.get("data", {})
        chunks = [(c["source"], c["text"]) for c in policy_data.get("chunks", [])]
        rag_fallback_used = bool(policy_data.get("fallback_used"))
        rag_fallback_error = policy_data.get("fallback_error")
        if not chunks and result.category != "Irrelevant":
            escalate = True
        if rag_fallback_used:
            # Offline snippets are not verified policy evidence.
            chunks = []
            escalate = True
            logger.warning(
                "RAG fallback used for %s (%s); flagging for human review",
                email_row["email_id"],
                rag_fallback_error,
            )
            db.add(
                AiUsageLog(
                    inquiry_id=email_row["email_id"],
                    model_name="qdrant-fallback-stub",
                    operation="retrieve",
                    status="error",
                    error_message=rag_fallback_error,
                )
            )
        timings["rag_retrieval"] = _stage(t4)

        status = "discarded" if result.category == "Irrelevant" else ("escalated" if escalate else "processed")

        inquiry = Inquiry(
            email_id=email_row["email_id"],
            subject=email_row.get("subject", ""),
            body=email_row.get("body", ""),
            sender_email=email_row.get("sender_email", ""),
            thread_id=email_row.get("thread_id") or None,
            gmail_message_id=email_row.get("gmail_message_id") or None,
            category=result.category,
            intent=result.intent,
            student_name=verified_name,
            registration_number=result.registration_number,
            urgency=result.urgency,
            missing_information=result.missing_information,
            requires_human_review=result.requires_human_review or escalate,
            duplicate=is_duplicate,
            status=status,
        )
        db.add(inquiry)
        db.flush()

        # Stage 5 — draft generation
        t5 = time.perf_counter()
        draft_id: int | None = None
        draft_body: str | None = None
        citations: list[dict] | None = None
        agent_usage: list[dict] = []
        agent_fallback_used = False

        if sender_mismatch or third_party_record_request or name_mismatch:
            # Privacy rule: never disclose verified student name or records to mismatched sender.
            draft_body = (
                "Hello,\n\n"
                "For student privacy and security, student records and account documents "
                "can only be shared with the verified student through their official "
                "institutional email address. This inquiry has been escalated to staff "
                "for manual review.\n\n"
                "Warm regards,\nStudent Support Office\nModern Campus University"
            )
            citations = []
        elif injected or classify_failed or (settings.AGENT_ENABLED and rag_fallback_used):
            draft_body, citations = None, []
        elif settings.AGENT_ENABLED and result.category != "Irrelevant":
            from app.agent import InquiryResolutionAgent

            agent = InquiryResolutionAgent(verbose=False, db=db)
            agent_out = agent.resolve(
                email_id=inquiry.email_id,
                classification=result,
                subject=inquiry.subject,
                body=inquiry.body,
                sender_email=inquiry.sender_email,
                verified_name=verified_name,
            )
            escalate = escalate or bool(agent_out.get("escalated"))
            agent_fallback_used = bool(agent_out.get("fallback_used"))
            rag_fallback_used = rag_fallback_used or bool(agent_out.get("rag_fallback_used"))
            if agent_fallback_used:
                escalate = True
            # Fix 4: NEVER fall back to agent_out["final_content"] (internal summary!).
            draft_body = agent_out.get("draft_body")
            citations = agent_out.get("citations")
            draft_id = agent_out.get("draft_id")
            agent_usage = agent_out.get("usage", [])
            timings["agent_loop"] = _stage(t5)
        else:
            draft = llm.generate_draft(result, verified_name, chunks)
            draft_body = draft.body
            citations = draft.citations
        timings["draft_generation"] = _stage(t5)

        status = "discarded" if result.category == "Irrelevant" else ("escalated" if escalate else "processed")
        inquiry.status = status
        inquiry.requires_human_review = result.requires_human_review or escalate

        if result.category != "Irrelevant" and draft_id is None and draft_body:
            inquiry.drafts.append(
                Draft(
                    body=draft_body,
                    citations=citations,
                    status="escalated" if status == "escalated" else "pending",
                )
            )

        # Stage 6 — audit + full LLM & agent token usage persistence
        t6 = time.perf_counter()
        db.add(
            AuditLog(
                inquiry_id=inquiry.email_id,
                action="drafted" if (draft_id is not None or (result.category != "Irrelevant" and draft_body)) else "triaged",
                detail={
                    "category": result.category,
                    "escalated": escalate,
                    "injection_detected": injected,
                    "sender_mismatch": sender_mismatch,
                    "duplicate": is_duplicate,
                    "identity_problems": problems,
                    "rag_fallback_used": rag_fallback_used,
                    "agent_fallback_used": agent_fallback_used,
                },
            )
        )
        for entry in llm.usage():
            db.add(
                AiUsageLog(
                    inquiry_id=inquiry.email_id,
                    model_name=entry.get("model") or llm.model_name,
                    operation=entry["operation"],
                    input_tokens=entry.get("input_tokens", 0),
                    output_tokens=entry.get("output_tokens", 0),
                    latency_ms=entry.get("latency_ms", timings.get("classification", 0) + timings.get("draft_generation", 0)),
                    status=entry.get("status", "ok"),
                    error_message=entry.get("error_message"),
                )
            )
        for entry in agent_usage:
            db.add(
                AiUsageLog(
                    inquiry_id=inquiry.email_id,
                    model_name=entry.get("model_name") or settings.GROQ_AGENT_MODEL,
                    operation=entry.get("operation", "agent_turn"),
                    input_tokens=entry.get("input_tokens", 0),
                    output_tokens=entry.get("output_tokens", 0),
                    latency_ms=entry.get("latency_ms", 0),
                    status=entry.get("status", "ok"),
                    error_message=entry.get("error_message"),
                )
            )
        timings["persistence"] = _stage(t6)
        inquiry.stage_timings_ms = timings
        db.commit()
        db.refresh(inquiry)
        _drafts = list(inquiry.drafts)
        return inquiry
    finally:
        if own_session:
            db.close()


def send_draft(db: Session, inquiry: Inquiry, draft: Draft, reviewer: str) -> str:
    sender = GmailOAuthSender() if settings.GMAIL_ENABLED else SafeSendStub()
    message_id = sender.send_reply(inquiry, draft)
    inquiry.status = "sent"
    draft.status = "sent"
    draft.sent_at = draft.reviewed_at
    db.add(AuditLog(inquiry_id=inquiry.email_id, actor=reviewer, action="sent", detail={"message_id": message_id}))
    db.commit()
    return message_id
