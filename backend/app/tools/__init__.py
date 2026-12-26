"""Tool layer for CollegeFlow.

Step 1 — deterministic tool functions in app/tools/functions.py. Each returns
{"status": "success", "data": ...} or {"status": "error", "error_code": ...,
"message": ...}, mirroring the reference implementation's contracts.

Step 2 — declarative tool schemas (TOOLS_SCHEMA) describing exactly those
tools to the LLM/agent.

Deliberate differences from the reference (e-commerce) pattern:

- There is no auto-executing financial/decision tool (no process_refund
  equivalent). Approval of scholarships, refunds, fee concessions and
  attendance condonation belongs to authorised staff only.
- The send/approve action exists as a function for the human approval
  endpoint's use, but it is registered in HUMAN_ONLY_TOOLS and is NEVER
  described to the model, so no prompt-injected email can dispatch mail.
"""

import logging

logger = logging.getLogger(__name__)

from app.tools.functions import (
    approve_and_send_draft,
    escalate_inquiry,
    lookup_student,
    search_policy,
    write_draft,
)
from app.tools.schemas import TOOLS_SCHEMA

SAFE_TOOLS = ["lookup_student", "search_policy", "write_draft", "escalate_inquiry"]

# Executable by the human approval endpoint only; excluded from TOOLS_SCHEMA
# and rejected by execute_tool() with PERMISSION_DENIED.
HUMAN_ONLY_TOOLS = ["approve_and_send_draft"]

_FUNCTIONS = {
    "lookup_student": lookup_student,
    "search_policy": search_policy,
    "write_draft": write_draft,
    "escalate_inquiry": escalate_inquiry,
    "approve_and_send_draft": approve_and_send_draft,
}


def execute_tool(name: str, arguments: dict, db=None) -> dict:
    """Single dispatch point for every tool call (agent loop, API, tests).

    Unknown names and human-only actions fail closed: the agent can never
    reach an approval or send path through this dispatcher.
    """
    if not isinstance(name, str) or not isinstance(arguments, dict) or "db" in arguments:
        return {"status":"error", "error_code":"INVALID_ARGUMENTS", "message":"Invalid tool arguments"}
    if name in HUMAN_ONLY_TOOLS:
        return {
            "status": "error",
            "error_code": "PERMISSION_DENIED",
            "message": (
                f"'{name}' is a human-only action. Use POST /api/drafts/{{draft_id}}/approve "
                "with an authenticated administrator reviewer."
            ),
        }
    function = _FUNCTIONS.get(name)
    if function is None or name not in SAFE_TOOLS:
        return {
            "status": "error",
            "error_code": "UNKNOWN_TOOL",
            "message": f"Tool '{name}' is not part of the published tool contract.",
        }
    try:
        if db is not None:
            return function(**arguments, db=db)
        return function(**arguments)
    except Exception as exc:
        logger.exception("Tool %s failed", name)
        code = "INVALID_ARGUMENTS" if isinstance(exc, TypeError) else "TOOL_EXECUTION_ERROR"
        return {"status":"error", "error_code":code, "message":type(exc).__name__}
