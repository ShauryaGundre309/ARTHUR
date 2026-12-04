import json

import pytest

from app import security
from app import tools


def test_unknown_tool_is_denied():
    with pytest.raises(PermissionError):
        security.check_tool_permission("run_shell")


def test_approval_required_tool_is_blocked_until_workflow_exists(monkeypatch):
    monkeypatch.setitem(
        security.TOOL_POLICIES,
        "future_file_writer",
        {
            "risk": "high",
            "permission": "approval_required",
            "description": "Test-only future tool.",
        },
    )
    with pytest.raises(PermissionError, match="approval"):
        security.check_tool_permission("future_file_writer")


def test_audit_event_does_not_store_argument_values(tmp_path, monkeypatch):
    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("ARTHUR_AUDIT_LOG_PATH", str(audit_file))

    security.record_audit_event(
        tool_name="web_search",
        outcome="success",
        duration_ms=2.5,
        argument_keys=["query"],
    )

    record = json.loads(audit_file.read_text(encoding="utf-8").strip())
    assert record["tool"] == "web_search"
    assert record["argument_keys"] == ["query"]
    assert "private search terms" not in audit_file.read_text(encoding="utf-8")


def test_read_recent_audit_events_newest_first(tmp_path, monkeypatch):
    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("ARTHUR_AUDIT_LOG_PATH", str(audit_file))

    security.record_audit_event(
        tool_name="calculator",
        outcome="success",
        duration_ms=1,
        argument_keys=["expression"],
    )
    security.record_audit_event(
        tool_name="web_search",
        outcome="error",
        duration_ms=2,
        argument_keys=["query"],
        error_type="RuntimeError",
    )

    events = security.read_recent_audit_events(limit=2)
    assert [event["tool"] for event in events] == ["web_search", "calculator"]


def test_calculator_tool_call_is_audited(tmp_path, monkeypatch):
    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("ARTHUR_AUDIT_LOG_PATH", str(audit_file))

    result = tools.execute_tool("calculator", {"expression": "2 + 2"})

    assert result["result"] == 4
    record = json.loads(audit_file.read_text(encoding="utf-8").strip())
    assert record["tool"] == "calculator"
    assert record["outcome"] == "success"
    assert record["argument_keys"] == ["expression"]


def test_invalid_arguments_are_audited_without_values(tmp_path, monkeypatch):
    audit_file = tmp_path / "audit.jsonl"
    monkeypatch.setenv("ARTHUR_AUDIT_LOG_PATH", str(audit_file))

    with pytest.raises(ValueError, match="exactly one argument"):
        tools.execute_tool("calculator", {"expression": "2 + 2", "secret": "do-not-log"})

    contents = audit_file.read_text(encoding="utf-8")
    assert "do-not-log" not in contents
    record = json.loads(contents.strip())
    assert record["outcome"] == "error"
    assert record["error_type"] == "ValueError"
