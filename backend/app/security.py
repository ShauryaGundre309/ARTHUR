
"""Central tool permission policy and privacy-conscious audit logging.

Tools must be explicitly registered as allowed or approval-required.
Approval-required tools remain blocked until a real approval workflow exists.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_POLICIES: dict[str, dict[str, Any]] = {
    "calculator": {
        "risk": "low",
        "permission": "allow",
        "description": "Local arithmetic; no external side effects.",
        "retry_safe": True,
    },
    "web_search": {
        "risk": "low",
        "permission": "allow",
        "description": "External read-only search request.",
        "retry_safe": True,
    },
    "web_extract": {
        "risk": "low",
        "permission": "allow",
        "description": "External read-only extraction of public web pages.",
        "retry_safe": True,
    },
    "laptop_source_search": {
        "risk": "low",
        "permission": "allow",
        "description": "Role-separated read-only search for laptop specs, reviews, and prices.",
        "retry_safe": True,
    },
    "laptop_source_search_batch": {
        "risk": "low",
        "permission": "allow",
        "description": "Batch role-separated read-only search for three laptop candidates.",
        "retry_safe": True,
    },
}

_AUDIT_LOCK = threading.Lock()


def get_tool_policy(tool_name: str) -> dict[str, Any]:
    """Return a copy of a tool's policy. Unknown tools are denied."""
    policy = TOOL_POLICIES.get(tool_name)
    if policy is None:
        return {
            "risk": "unknown",
            "permission": "deny",
            "description": "Tool is not registered in the permission policy.",
        }
    return dict(policy)


def check_tool_permission(tool_name: str) -> None:
    """Raise PermissionError unless the tool is explicitly allowed."""
    policy = get_tool_policy(tool_name)
    permission = policy["permission"]

    if permission == "allow":
        return

    if permission == "approval_required":
        raise PermissionError(
            f"Tool '{tool_name}' requires explicit user approval, but an "
            "approval workflow is not configured yet."
        )

    raise PermissionError(f"Tool '{tool_name}' is blocked by policy.")


def _audit_path() -> Path:
    """Resolve the audit path, with an optional environment override."""
    configured = os.getenv("ARTHUR_AUDIT_LOG_PATH", "").strip()

    if configured:
        return Path(configured).expanduser()

    # backend/data/tool_audit.jsonl
    return Path(__file__).resolve().parent.parent / "data" / "tool_audit.jsonl"


def record_audit_event(
    *,
    tool_name: str,
    outcome: str,
    duration_ms: float,
    argument_keys: list[str] | None = None,
    error_type: str | None = None,
) -> None:
    """Append a JSONL event without storing argument values."""
    event: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": str(tool_name)[:100],
        "outcome": str(outcome)[:30],
        "duration_ms": max(0.0, float(duration_ms)),
        "argument_keys": [
            str(key)[:100] for key in (argument_keys or [])[:20]
        ],
    }

    if error_type:
        event["error_type"] = str(error_type)[:100]

    path = _audit_path()

    with _AUDIT_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def read_recent_audit_events(limit: int = 100) -> list[dict[str, Any]]:
    """Read recent audit records, newest first."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer.")

    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000.")

    path = _audit_path()

    if not path.exists():
        return []

    with _AUDIT_LOCK:
        with path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()[-limit:]

    events: list[dict[str, Any]] = []

    for line in reversed(lines):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue

        if isinstance(item, dict):
            events.append(item)

    return events
