from fastapi import APIRouter, Depends

from app.auth import require_admin
from app.tools import HUMAN_ONLY_TOOLS, SAFE_TOOLS, TOOLS_SCHEMA

router = APIRouter(
    prefix="/api/tools",
    tags=["tools"],
    dependencies=[Depends(require_admin)],
)


@router.get("")
def list_tools():
    """Publish the agent's read-only tool contract (schemas only; no live execute route)."""
    return {
        "tools": TOOLS_SCHEMA,
        "callable_by_agent": SAFE_TOOLS,
        "human_only": HUMAN_ONLY_TOOLS,
    }
