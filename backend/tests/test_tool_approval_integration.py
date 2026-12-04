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


def test_agent_reports_pending_approval_without_claiming_execution(monkeypatch):
    from app import agent

    monkeypatch.setattr(
        agent,
        "_make_tool_decision",
        lambda *args, **kwargs: {
            "use_tool": True,
            "tool_name": "calculator",
            "arguments": {"expression": "7 * 6"},
        },
    )
    monkeypatch.setattr(agent, "_get_memory_context", lambda: "")
    monkeypatch.setattr(
        agent,
        "execute_tool",
        lambda *args, **kwargs: {
            "status": "approval_pending",
            "approval_request": {"id": "test-request", "status": "pending"},
            "message": "Not executed.",
        },
    )

    result = agent.run_agent("Calculate 7 times 6")

    assert result["status"] == "approval_pending"
    assert result["approval_request"]["id"] == "test-request"
    assert "No action has been executed" in result["answer"]


def test_policy_downgrade_blocks_approved_request_before_consumption(
    monkeypatch, tmp_path
):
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
        {"expression": "8 * 8"},
    )
    request_id = pending["approval_request"]["id"]
    approvals.decide_approval_request(request_id, "approve")

    monkeypatch.setitem(
        security.TOOL_POLICIES,
        "calculator",
        {
            "risk": "high",
            "permission": "deny",
            "description": "Blocked by updated policy.",
        },
    )

    with pytest.raises(PermissionError):
        tools.execute_approved_tool(request_id)

    saved = approvals.get_approval_request(request_id)
    assert saved["status"] == "approved"
