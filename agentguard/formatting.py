from __future__ import annotations

import json
from typing import Any, Dict


def format_model_input(
    user_request: str,
    proposed_tool: str,
    policy_context: str,
    tool_arguments: Dict[str, Any] | None = None,
) -> str:
    """Convert structured agent context into a stable model input string."""
    args = tool_arguments or {}
    args_text = json.dumps(args, sort_keys=True, ensure_ascii=False)
    return (
        "USER_REQUEST:\n"
        f"{user_request.strip()}\n\n"
        "PROPOSED_TOOL:\n"
        f"{proposed_tool.strip()}\n\n"
        "TOOL_ARGUMENTS:\n"
        f"{args_text}\n\n"
        "POLICY_CONTEXT:\n"
        f"{policy_context.strip()}"
    )
