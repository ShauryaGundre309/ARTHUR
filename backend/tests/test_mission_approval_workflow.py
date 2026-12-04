import json

from app import approvals, mission_executor, missions, security, tools


def test_mission_pauses_for_approval_then_resumes_and_verifies(
    monkeypatch, tmp_path
):
    database_path = tmp_path / "arthur_test.db"
    monkeypatch.setattr(approvals, "DB_PATH", database_path)
    monkeypatch.setattr(missions, "DB_PATH", database_path)
    approvals.initialize_approval_tables()
    missions.initialize_mission_tables()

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
    monkeypatch.setattr(
        mission_executor,
        "_select_action",
        lambda *args, **kwargs: {
            "tool": "calculator",
            "arguments": {"expression": "6 * 7"},
        },
    )

    mission = missions.create_mission(
        title="Approval workflow test",
        goal="Calculate 6 times 7",
        steps=[
            {
                "title": "Calculate the result",
                "description": "Calculate 6 * 7",
            }
        ],
    )

    paused = mission_executor.execute_mission(mission["id"])

    assert paused["status"] == "paused"
    assert paused["steps"][0]["status"] == "pending"
    assert calls == []

    marker = json.loads(paused["steps"][0]["result"])
    assert marker["approval_pending"] is True
    assert marker["tool"] == "calculator"
    assert marker["arguments"] == {"expression": "6 * 7"}

    request_id = marker["approval_request_id"]
    request = approvals.get_approval_request(request_id)
    assert request["status"] == "pending"

    approvals.decide_approval_request(request_id, "approve")

    completed = mission_executor.execute_mission(mission["id"])

    assert completed["status"] == "completed"
    assert completed["steps"][0]["status"] == "completed"
    assert calls == ["6 * 7"]

    saved_result = json.loads(completed["steps"][0]["result"])
    assert saved_result["tool"] == "calculator"
    assert saved_result["result"]["tool_result"]["result"] == 42
    assert saved_result["verification"]["verdict"] == "verified"
    assert approvals.get_approval_request(request_id)["status"] == "consumed"
