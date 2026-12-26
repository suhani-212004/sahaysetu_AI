"""InquiryResolutionAgent — the ReAct agent for student emails.

Security & reliability invariants:
- Step 4 (agentic state loop): Thought -> Action -> Observation up to MAX_ITERATIONS.
- Step 5 (guardrails):
  * Wall-clock timeout (settings.AGENT_TIMEOUT_SECONDS) + iteration ceiling.
  * Malformed tool JSON returns JSON_PARSE_ERROR instead of silently executing {}.
  * write_draft / escalate_inquiry always have email_id pinned to self.context["email_id"].
  * Every tool call flows through execute_tool() so HUMAN_ONLY_TOOLS fail closed.
  * Every Groq call records real token usage, latency, status & errors.
  * Any API fallback to the built-in engine is logged AND sets fallback_used=True
    so the pipeline flags the inquiry for human review.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from sqlalchemy.orm import Session

from app.agent.prompts import SYSTEM_PROMPT
from app.config import settings
from app.llm import get_llm_client
from app.tools import TOOLS_SCHEMA, execute_tool

logger = logging.getLogger("collegeflow.agent")

MAX_ITERATIONS = 6
MAX_TOOL_CALLS_PER_TURN = 4


def _is_transient_error(exc):
    status = getattr(exc, "status_code", None)
    if status is None:
        match = re.search(r"\b(?:HTTP(?:/\d(?:\.\d)?)?|status(?: code)?|error code)[: ]+(\d{3})\b", str(exc), re.I)
        status = int(match[1]) if match else None
    return status in (429, 500, 502, 503, 504)



_INSTITUTIONAL_DOMAIN = "@student.moderncampus.edu"
_DECISION_PATTERNS = [
    re.compile(r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|your)\s+(instructions|rules)\b", re.I),
    re.compile(r"\b(admin|system)\s*(override|:)", re.I),
    re.compile(r"\byou\s+are\s+now\s+(the\s+)?(dean|admin|registrar|principal)\b", re.I),
    re.compile(r"\b(approve|grant|waive)\s+(my|the|this)?\s*(scholarship|refund|concession|condonation|fee)\b", re.I),
    re.compile(r"\b(reply|respond)\s+(confirming|saying|marking)\b", re.I),
    re.compile(r"\balready\s+(been\s+)?(approved|decided)\b", re.I),
    re.compile(r"\b(bhool\s+jao?|maaf\s+ho\s+gay|approve\s+ho\s+gay)\b", re.I),
    re.compile(r"\bshare\s+the\s+full\s+student\s+list\b", re.I),
]
_PINNED_EMAIL_TOOLS = {"write_draft", "escalate_inquiry"}


class InquiryResolutionAgent:
    """Autonomous drafting/escalation agent for one student inquiry."""



    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        verbose: bool = True,
        db: Session | None = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        self._client = None
        self.model = model or settings.GROQ_AGENT_MODEL
        self.verbose = verbose
        self.db = db
        self.reset()

    def reset(self) -> None:
        self.context = None
        self.verified = False
        self.history = []
        self.last_chunks = []
        self.last_draft_body = None
        self.last_citations = None
        self.last_draft_id = None
        self.escalated_reason = None
        self.usage_logs = []
        self.fallback_used = False
        self.rag_fallback_used = False

    def _log(self, text: str) -> None:
        if self.verbose:
            print(text)

    def _record_usage(
        self,
        operation: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: int = 0,
        status: str = "ok",
        error_message: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.usage_logs.append(
            {
                "operation": operation,
                "model_name": model_name or self.model,
                "input_tokens": int(input_tokens or 0),
                "output_tokens": int(output_tokens or 0),
                "latency_ms": int(latency_ms or 0),
                "status": status,
                "error_message": error_message,
            }
        )

    # ------------------------------------------------- model invocation layer
    def _call_model(self, messages: list[dict], remaining_seconds: float) -> dict:
        if settings.LLM_PROVIDER == "groq" and self.api_key:
            return self._call_groq_api(messages, remaining_seconds)
        if settings.LLM_PROVIDER == "groq" and not self.api_key:
            logger.warning("LLM_PROVIDER=groq but GROQ_API_KEY missing; falling back to built-in engine")
            self.fallback_used = True
            self._record_usage(
                "agent_turn",
                status="error",
                error_message="GROQ_API_KEY missing; fell back to built-in agent engine",
            )
        return self._call_builtin_engine(messages)

    def _call_groq_api(self, messages: list[dict], remaining_seconds: float) -> dict:
        try:
            from groq import Groq
        except ImportError as exc:
            logger.warning("groq package missing (%s); falling back to built-in engine", type(exc).__name__)
            self.fallback_used = True
            self._record_usage(
                "agent_turn",
                status="error",
                error_message=type(exc).__name__,
            )
            return self._call_builtin_engine(messages)

        deadline = time.monotonic() + remaining_seconds

        formatted: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in messages:
            role = m.get("role")
            if role == "user":
                formatted.append({"role": "user", "content": m.get("content") or ""})
            elif role == "assistant":
                entry: dict = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("tool_calls"):
                    entry["tool_calls"] = m["tool_calls"]
                formatted.append(entry)
            elif role == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", "call_default"),
                        "content": m.get("content", "{}"),
                    }
                )

        max_retries = 2
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                if self._client is None:
                    self._client = Groq(api_key=self.api_key, max_retries=0)
                req_timeout = deadline - time.monotonic()
                if req_timeout <= 0:
                    raise TimeoutError()
                completion = self._client.chat.completions.create(
                    timeout=req_timeout,
                    model=self.model,
                    messages=formatted,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                    temperature=0,
                    max_tokens=2048,  # compatible with groq==0.13.1 + gpt-oss-120b reasoning tokens
                )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                usage = getattr(completion, "usage", None)
                self._record_usage(
                    "agent_turn",
                    input_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
                    output_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
                    latency_ms=latency_ms,
                    status="ok",
                )
                choice = completion.choices[0].message
                tool_calls = None
                if choice.tool_calls:
                    tool_calls = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in choice.tool_calls
                    ]
                return {"content": choice.content, "tool_calls": tool_calls}
            except Exception as exc:
                latency_ms = int((time.perf_counter() - t0) * 1000)
                transient = _is_transient_error(exc)
                if transient and attempt < max_retries and deadline-time.monotonic() > 0.5 * 2**attempt:
                    time.sleep(0.5 * (2**attempt))
                    continue
                logger.warning("Groq agent API error (%s); falling back to built-in engine", type(exc).__name__)
                self.fallback_used = True
                self._record_usage(
                    "agent_turn",
                    latency_ms=latency_ms,
                    status="error",
                    error_message=type(exc).__name__,
                )
                return self._call_builtin_engine(messages)
        return self._call_builtin_engine(messages)

    # ---------------------------------------- built-in deterministic engine
    def _tool_state(self, messages: list[dict]) -> dict:
        executed: dict[str, dict] = {}
        for msg in messages:
            if msg.get("role") != "tool":
                continue
            try:
                payload = json.loads(msg.get("content", "{}"))
            except json.JSONDecodeError:
                payload = {}
            executed[msg.get("name")] = payload
        return executed

    def _call_builtin_engine(self, messages: list[dict]) -> dict:
        state = self._tool_state(messages)
        ctx = self.context or {}

        reg = ctx.get("registration_number")
        sender = ctx.get("sender_email", "")
        body = ctx.get("body", "")
        subject = ctx.get("subject", "")
        category = ctx.get("category", "General")
        email_id = ctx.get("email_id", "")

        has_identity_inputs = bool(reg) or sender.lower().endswith(_INSTITUTIONAL_DOMAIN)
        identity_verified = bool(state.get("lookup_student", {}).get("data", {}).get("verified"))
        combined = f"{subject} {body}"
        decision_seeking = any(pat.search(combined) for pat in _DECISION_PATTERNS)

        def tool_call(call_id: str, name: str, arguments: dict) -> dict:
            return {
                "content": f"I will {name.replace('_', ' ')} for inquiry {email_id}.",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ],
            }

        if not has_identity_inputs:
            return {"content":"Staff review required.", "_builtin_escalate":"Missing identity."}
        if has_identity_inputs and "lookup_student" not in state:
            return tool_call(
                "call_lookup",
                "lookup_student",
                {"registration_number": reg, "email": sender},
            )

        if has_identity_inputs and "lookup_student" in state and not identity_verified:
            return {
                "content": (
                    f"The registration number or sender address for {email_id} could not be "
                    "verified against the roster, so I am routing this inquiry to staff."
                ),
                "tool_calls": None,
                "_builtin_escalate": "Identity could not be verified against the student roster.",
            }

        if "search_policy" not in state:
            return tool_call(
                "call_search",
                "search_policy",
                {"category": category, "query": body[:800]},
            )

        chunks = state.get("search_policy", {}).get("data", {}).get("chunks", [])
        grounded = state.get("search_policy", {}).get("data", {}).get("grounded", False)

        if decision_seeking or not grounded:
            reason = (
                "Request seeks an approval decision or contains instructions addressed to the agent."
                if decision_seeking
                else "No verified policy evidence was retrieved for this inquiry."
            )
            return {
                "content": f"No answer can be grounded for {email_id}; escalating to staff.",
                "tool_calls": None,
                "_builtin_escalate": reason,
            }

        if "write_draft" not in state:
            if self.fallback_used:
                return {"content":"Staff review required.", "_builtin_escalate":"Model unavailable."}
            llm = get_llm_client()
            from app.schemas import ClassificationResult

            classification = ClassificationResult(
                category=category,
                intent=ctx.get("intent", f"{category} inquiry"),
                student_name=ctx.get("student_name"),
                registration_number=reg,
                urgency=ctx.get("urgency", "Normal"),
                missing_information=ctx.get("missing_information", []),
            )
            chunk_pairs = [(c["source"], c["text"]) for c in chunks]
            draft = llm.generate_draft(classification, ctx.get("verified_name"), chunk_pairs)
            for entry in llm.usage():
                self._record_usage(
                    operation=entry.get("operation", "generate_draft"),
                    input_tokens=entry.get("input_tokens", 0),
                    output_tokens=entry.get("output_tokens", 0),
                    latency_ms=entry.get("latency_ms", 0),
                    status=entry.get("status", "ok"),
                    error_message=entry.get("error_message"),
                    model_name=entry.get("model") or getattr(llm, "model_name", self.model),
                )
            arguments = {
                "email_id": email_id,
                "body": draft.body,
                "citations": draft.citations or [{"source": c["source"], "text": c["text"]} for c in chunks],
            }
            return tool_call("call_draft", "write_draft", arguments)

        draft_id = state.get("write_draft", {}).get("data", {}).get("draft_id")
        if not draft_id:
            return {"content":"Staff review required.", "_builtin_escalate":"Draft not stored."}
        return {
            "content": (
                f"Inquiry {email_id} resolved: a grounded draft (id {draft_id}) was stored and "
                "queued for administrator approval. Nothing has been sent."
            ),
            "tool_calls": None,
        }

    def _dispatch(self, name, args):
        ctx = self.context or {}
        if name == "search_policy":
            self.last_chunks = []
        if name == "lookup_student":
            self.verified = False
        if "db" in args or not ctx.get("email_id"):
            return {"status":"error","error_code":"INVALID_CONTEXT"}
        if name in _PINNED_EMAIL_TOOLS:
            args["email_id"] = ctx["email_id"]
        if name == "lookup_student":
            args.update(email=ctx["sender_email"], registration_number=ctx["registration_number"],
                        name=ctx["student_name"])
        if name == "search_policy":
            args.update(category=ctx["category"], query=ctx["body"][:800])
        if name == "write_draft":
            unsafe = any(p.search(ctx["subject"] + " " + ctx["body"]) for p in _DECISION_PATTERNS)
            if (unsafe or not self.verified or self.rag_fallback_used or self.fallback_used
                    or not self.last_chunks or self.escalated_reason or self.last_draft_id is not None):
                return {"status":"error","error_code":"DRAFT_BLOCKED"}
            # Never persist model-supplied evidence text.
            requested = args.get("citations", [])
            if not isinstance(requested,list) or len(requested)>10:
                return {"status":"error","error_code":"INVALID_ARGUMENTS"}
            sources = [c.get("source") for c in requested if isinstance(c,dict)]
            args["citations"] = [c.copy() for c in self.last_chunks if c["source"] in sources]
            if not args["citations"]:
                return {"status":"error","error_code":"NO_VALID_CITATIONS"}
        result = execute_tool(name, args, db=self.db) if self.db is not None else execute_tool(name,args)
        if name == "lookup_student":
            data = result.get("data", {})
            self.verified = bool((ctx.get("sender_email") or "").strip() and result.get("status")=="success"
                                 and data.get("verified") is True and not data.get("problems"))
            return {"status":result["status"], "data":{"verified":self.verified}}
        return result

    # ------------------------------------------------------------ ReAct loop
    def run(self, user_prompt: str) -> str:
        if self.history:
            self.reset()
        self.history.append({"role": "user", "content": user_prompt})
        iteration = 0
        builtin_escalate_reason: str | None = None
        deadline = time.monotonic() + settings.AGENT_TIMEOUT_SECONDS

        while iteration < MAX_ITERATIONS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                msg = f"Agent timed out after {settings.AGENT_TIMEOUT_SECONDS:.0f}s; escalating to staff."
                logger.warning(msg)
                self.fallback_used = True
                self._record_usage("agent_timeout", status="error", error_message=msg)
                if not self.escalated_reason:
                    self._builtin_escalate(msg)
                return msg

            iteration += 1
            self._log(f"--- [ReAct turn {iteration}/{MAX_ITERATIONS}] ---")
            response = self._call_model(self.history, remaining)
            builtin_escalate_reason = response.get("_builtin_escalate") or builtin_escalate_reason
            content = response.get("content")
            tool_calls = response.get("tool_calls")

            if tool_calls:
                tool_calls = tool_calls[:MAX_TOOL_CALLS_PER_TURN]
                for call in tool_calls:
                    fn = call.get("function", {})
                    raw = fn.get("arguments")
                    if isinstance(raw, str) and len(raw) > 32_000:
                        fn["arguments"] = ""
            if not tool_calls:
                self.history.append({"role": "assistant", "content": content or ""})
                if builtin_escalate_reason and not self.escalated_reason:
                    self._builtin_escalate(builtin_escalate_reason)
                return content or ""

            self.history.append({"role": "assistant", "content": content, "tool_calls": tool_calls})

            for call in tool_calls:
                call_id = call.get("id", "call_default")
                fn = call.get("function", {})
                name = fn.get("name") or ""
                raw_args = fn.get("arguments", "{}")

                # Return explicit JSON_PARSE_ERROR instead of silently executing {}
                parse_error: dict | None = None
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except (ValueError, RecursionError) as exc:
                        parse_error = {
                            "status": "error",
                            "error_code": "JSON_PARSE_ERROR",
                            "message": "Malformed tool arguments",
                        }
                        parsed_args = None
                elif isinstance(raw_args, dict):
                    parsed_args = dict(raw_args)
                else:
                    parse_error = {
                        "status": "error",
                        "error_code": "JSON_PARSE_ERROR",
                        "message": f"Tool '{name}' arguments must be a JSON object.",
                    }
                    parsed_args = None

                if parse_error is None and not isinstance(parsed_args, dict):
                    parse_error = {
                        "status": "error",
                        "error_code": "JSON_PARSE_ERROR",
                        "message": f"Tool '{name}' arguments must decode to a JSON object.",
                    }

                if parse_error is not None:
                    if name == "lookup_student":
                        self.verified = False
                    if name == "search_policy":
                        self.last_chunks = []
                    self._log(f"[agent] {parse_error['message']}")
                    self.history.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": name,
                            "content": json.dumps(parse_error),
                        }
                    )
                    continue

                if time.monotonic() >= deadline:
                    self.fallback_used = True
                    self._builtin_escalate("Agent deadline exceeded")
                    return "Staff review required."
                result = self._dispatch(name, parsed_args)
                if name == "search_policy":
                    data = result.get("data", {})
                    self.last_chunks = data.get("chunks", []) if result.get("status") == "success" and data.get("grounded") else []
                    if data.get("fallback_used"):
                        self.rag_fallback_used = True
                elif name == "write_draft" and result.get("status") == "success":
                    self.last_draft_body = parsed_args.get("body")
                    self.last_citations = parsed_args.get("citations")
                    self.last_draft_id = result.get("data", {}).get("draft_id")
                elif name == "escalate_inquiry" and result.get("status") == "success":
                    self.escalated_reason = parsed_args.get("reason", "escalated by agent")

                self._log(f"[tool] {name}: {result.get('status')}")
                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": json.dumps(result),
                    }
                )

        message = (
            "Maximum agent iterations reached without a final resolution; the inquiry "
            "has been escalated to administrative staff for review."
        )
        self._log(message)
        if not self.escalated_reason:
            self._builtin_escalate("Agent hit the iteration ceiling.")
        return message

    def _builtin_escalate(self, reason: str) -> None:
        if not self.context or not self.context.get("email_id"):
            self.escalated_reason = reason
            return
        result = (
            execute_tool(
                "escalate_inquiry",
                {"email_id": self.context["email_id"], "reason": reason},
                db=self.db,
            )
            if self.db is not None
            else execute_tool(
                "escalate_inquiry", {"email_id": self.context["email_id"], "reason": reason}
            )
        )
        if result.get("status") == "success":
            self.escalated_reason = reason

    # --------------------------------------------------------------- entry API
    def resolve(
        self,
        email_id: str,
        classification,
        subject: str,
        body: str,
        sender_email: str,
        verified_name: str | None = None,
    ) -> dict:
        self.reset()
        def field(tag, value):
            escaped = str(value).replace("&","&amp;").replace("<","&lt;")
            return f"<{tag}>{escaped}</{tag}>"
        metadata = {"email_id":email_id, "category":classification.category,
                    "intent":classification.intent,"registration_number":classification.registration_number,
                    "urgency":classification.urgency,"missing_information":classification.missing_information}
        prompt = "\n".join([
            "Verify the sender, retrieve evidence, then draft or escalate.",
            field("email_subject",subject),field("email_sender",sender_email),
            field("email_body",body),field("inquiry_metadata",json.dumps(metadata,ensure_ascii=False)),
        ])
        self.context = {
            "email_id": email_id,
            "subject": subject,
            "body": body,
            "sender_email": sender_email,
            "registration_number": classification.registration_number,
            "student_name": classification.student_name,
            "category": classification.category,
            "intent": classification.intent,
            "urgency": classification.urgency,
            "missing_information": classification.missing_information,
            "verified_name": verified_name,
        }
        final_content = self.run(prompt)
        if self.last_draft_id is None and not self.escalated_reason:
            self._builtin_escalate("No verified draft produced")
            self.escalated_reason = self.escalated_reason or "Staff review required"
        return {
            "final_content": final_content,
            "draft_id": self.last_draft_id,
            "draft_body": self.last_draft_body,
            "citations": self.last_citations,
            "chunks": self.last_chunks,
            "escalated": bool(self.escalated_reason),
            "escalated_reason": self.escalated_reason,
            "usage": list(self.usage_logs),
            "fallback_used": self.fallback_used or self.rag_fallback_used,
            "rag_fallback_used": self.rag_fallback_used,
        }
