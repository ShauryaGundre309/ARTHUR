import json
import sqlite3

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
    assert saved_result["result"]["result"] == 42
    assert saved_result["verification"]["verdict"] == "verified"
    assert approvals.get_approval_request(request_id)["status"] == "consumed"

def _create_paused_approval_mission(monkeypatch, tmp_path):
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
        title="Approval lifecycle test",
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
    assert calls == []

    marker = json.loads(paused["steps"][0]["result"])
    assert marker["approval_pending"] is True
    return database_path, mission, paused, marker, calls


def test_rejected_mission_approval_stays_paused_without_reprompting(
    monkeypatch, tmp_path
):
    _, mission, paused, marker, calls = _create_paused_approval_mission(
        monkeypatch, tmp_path
    )
    request_id = marker["approval_request_id"]

    rejected = approvals.decide_approval_request(request_id, "reject")
    assert rejected["status"] == "rejected"

    after_rejection = mission_executor.execute_mission(mission["id"])

    assert after_rejection["status"] == "paused"
    assert after_rejection["steps"][0]["status"] == "pending"
    assert json.loads(after_rejection["steps"][0]["result"]) == marker
    assert calls == []
    assert approvals.get_approval_request(request_id)["status"] == "rejected"

    # A repeated resume must not silently create another approval request.
    repeated_resume = mission_executor.execute_mission(mission["id"])
    assert repeated_resume["status"] == "paused"
    assert repeated_resume["steps"][0]["result"] == after_rejection["steps"][0]["result"]
    assert len(approvals.list_approval_requests(status=None)) == 1
    assert calls == []


def test_expired_mission_approval_requires_a_fresh_approval_on_resume(
    monkeypatch, tmp_path
):
    database_path, mission, paused, marker, calls = (
        _create_paused_approval_mission(monkeypatch, tmp_path)
    )
    old_request_id = marker["approval_request_id"]

    # Expire the pending request deterministically without waiting ten minutes.
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "UPDATE approval_requests SET expires_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", old_request_id),
        )

    resumed = mission_executor.execute_mission(mission["id"])

    assert resumed["status"] == "paused"
    assert resumed["steps"][0]["status"] == "pending"
    assert calls == []
    assert approvals.get_approval_request(old_request_id)["status"] == "expired"

    new_marker = json.loads(resumed["steps"][0]["result"])
    assert new_marker["approval_pending"] is True
    assert new_marker["approval_request_id"] != old_request_id

    new_request = approvals.get_approval_request(
        new_marker["approval_request_id"]
    )
    assert new_request["status"] == "pending"
    assert new_request["tool_name"] == "calculator"
    assert new_request["arguments"] == {"expression": "6 * 7"}
    assert new_request["execution_mode"] == "mission"
    assert len(approvals.list_approval_requests(status=None)) == 2

