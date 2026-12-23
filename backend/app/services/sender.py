"""Outbound sender guard.

GmailOAuthSender is the TODO slot for the real Gmail API integration:
OAuth 2.0 credentials, messages.send with the thread id of the original
inquiry, and sending allowed ONLY for drafts whose status is "approved".
Until then SafeSendStub logs the would-be reply so guardrails can be tested.
"""

import re

from app.models import Draft, Inquiry

_SINGLE_EMAIL_RE = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+$")


def _guard_send(inquiry: Inquiry, draft: Draft) -> None:
    """Defense-in-depth invariants enforced immediately before any outbound send."""
    if draft.status != "approved" or not draft.reviewed_by:
        raise PermissionError("Refused to send: draft lacks human approval.")
    if inquiry.status in ("sent", "rejected"):
        raise PermissionError(f"Refused to send: inquiry is already {inquiry.status}.")


def _sanitize_header_value(value: str, field: str) -> str:
    if "\r" in value or "\n" in value:
        raise ValueError(f"Refused to send: newline detected in {field} header.")
    return value.strip()


class BaseSender:
    def send_reply(self, inquiry: Inquiry, draft: Draft) -> str:
        raise NotImplementedError


class SafeSendStub(BaseSender):
    def send_reply(self, inquiry: Inquiry, draft: Draft) -> str:
        _guard_send(inquiry, draft)
        return f"stub-sent::{inquiry.email_id}::v{draft.version}"


class GmailOAuthSender(BaseSender):
    """Real Gmail sender, activated with GMAIL_ENABLED=1 plus OAuth files.

    Guardrails are identical to the stub: approval and inquiry state are
    re-checked here, and outbound headers are validated against CRLF/multi-recipient
    injection so Gmail credentials alone can never cause an unsafe send.
    """

    def send_reply(self, inquiry: Inquiry, draft: Draft) -> str:
        _guard_send(inquiry, draft)
        to_addr = _sanitize_header_value(inquiry.sender_email or "", "recipient")
        if not _SINGLE_EMAIL_RE.match(to_addr):
            raise ValueError(f"Refused to send: invalid single recipient address {to_addr!r}.")
        subject = _sanitize_header_value(inquiry.subject or "", "subject")
        thread_id = _sanitize_header_value(getattr(inquiry, "thread_id", "") or "", "thread_id")
        in_reply_to = _sanitize_header_value(
            getattr(inquiry, "gmail_message_id", "") or "", "in_reply_to"
        )

        from app.integrations.gmail_fetch import send_reply_message

        return send_reply_message(
            to=to_addr,
            subject=subject,
            body=draft.body,
            thread_id=thread_id,
            in_reply_to=in_reply_to,
        )
