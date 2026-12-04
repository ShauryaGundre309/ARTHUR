import pytest

from app import approvals, security, tools


def test_approval_required_tool_waits_then_executes_once(monkeypatch, tmp_path):
    monkeypatch.setattr(approvals, "DB_PATH", tmp_path / "approvals.db")
    approvals.initialize_approval_tables()

    monkeypatch.setitem(
        security.TOOL_POLICIES,
        "calculator",
        {
            "risk": "medium",
            "permission": "approval_required",
            "description": "Test-only approval-required calculator.",
        },
    )

    calls = []
    original_calculator = tools.TOOLS["calculator"]

    def tracked_calculator(expression):
        calls.append(expression)
        return original_calculator(expression)

    monkeypatch.setitem(tools.TOOLS, "calculator", tracked_calculator)

    pending = tools.execute_tool(
        "calculator",
        {"expression": "2 + 3"},
    )

    assert pending["status"] == "approval_pending"
    assert pending["approval_request"]["status"] == "pending"
    assert calls == []

    request_id = pending["approval_request"]["id"]
    approvals.decide_approval_request(request_id, "approve")

    executed = tools.execute_approved_tool(request_id)

    assert executed["status"] == "executed"
    assert executed["tool_used"] == "calculator"
    assert executed["tool_result"]["result"] == 5
    assert calls == ["2 + 3"]

    with pytest.raises(ValueError):
        tools.execute_approved_tool(request_id)

    assert calls == ["2 + 3"]


def test_rejected_approval_cannot_execute(monkeypatch, tmp_path):
    monkeypatch.setattr(approvals, "DB_PATH", tmp_path / "approvals.db")
    approvals.initialize_approval_tables()

    monkeypatch.setitem(
        security.TOOL_POLICIES,
        "calculator",
        {
            "risk": "medium",
            "permission": "approval_required",
            "description": "Test-only approval-required calculator.",
        },
    )

    pending = tools.execute_tool(
        "calculator",
        {"expression": "10 * 10"},
    )
    request_id = pending["approval_request"]["id"]
    approvals.decide_approval_request(request_id, "reject")

    with pytest.raises(ValueError):
        tools.execute_approved_tool(request_id)
