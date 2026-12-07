"""End-to-end recovery tests across tool execution and mission persistence."""

import pytest
from fastapi.testclient import TestClient

from app import emergency_stop, execution_journal, main, mission_executor, missions, tools
from app.auth import require_api_key
from app.emergency_stop import EmergencyStopActive


@pytest.fixture
def recovery_lifecycle_db(monkeypatch, tmp_path):
    database = tmp_path / "recovery-lifecycle.db"
    monkeypatch.setattr(execution_journal, "DB_PATH", database)
    monkeypatch.setattr(missions, "DB_PATH", database)
    monkeypatch.setattr(emergency_stop, "DB_PATH", database)
    monkeypatch.setenv("ARTHUR_API_KEY", "test-key-" + "r" * 48)
    main.app.dependency_overrides[require_api_key] = lambda: True
    missions.initialize_mission_tables()
    execution_journal.initialize_execution_journal()
    emergency_stop.initialize_emergency_stop()
    yield database
    main.app.dependency_overrides.pop(require_api_key, None)


client = TestClient(main.app)


def _start_mission_with_running_step(title="Crash boundary"):
    mission = missions.create_mission(
        title,
        "Exercise the complete interrupted execution lifecycle",
        [
            {"title": "First action", "description": "Run first operation"},
            {"title": "Second action", "description": "Run second operation"},
        ],
    )
    missions.change_mission_status(mission["id"], "running")
    first = mission["steps"][0]
    missions.change_step_status(mission["id"], first["id"], "running")
    return mission, first


def test_successful_tool_then_crash_can_be_human_resolved_and_resumed(
    recovery_lifecycle_db, monkeypatch
):
    calls = []
    monkeypatch.setitem(
        tools.TOOLS,
        "calculator",
        lambda expression: calls.append(expression) or {"result": 4},
    )
    mission, first = _start_mission_with_running_step()

    # Simulate the tool returning, then the process dying before the mission
    # step result/status is persisted.
    first_attempt = tools.execute_tool(
        "calculator",
        {"expression": "2 + 2"},
        mission_id=mission["id"],
        step_id=first["id"],
    )
    assert first_attempt["result"] == 4
    attempts = execution_journal.list_execution_attempts(mission_id=mission["id"])
    assert attempts[0]["status"] == "succeeded"

    missions.recover_interrupted_missions()
    execution_journal.recover_interrupted_attempts()
    assert missions.get_mission(mission["id"])["status"] == "paused"
    assert missions.get_mission(mission["id"])["steps"][0]["status"] == "running"

    # Human confirms the external outcome was not completed; authorization
    # resets the step but does not execute anything.
    response = client.post(
        f"/execution-attempts/{attempts[0]['id']}/resolution",
        json={
            "decision": "retry_authorized",
            "note": "I checked the target system and verified no change occurred.",
        },
    )
    assert response.status_code == 200
    assert response.json()["attempt"]["status"] == "succeeded"
    assert response.json()["attempt"]["resolution"] == "retry_authorized"
    assert len(calls) == 1
    saved = missions.get_mission(mission["id"])
    assert saved["status"] == "paused"
    assert saved["steps"][0]["status"] == "pending"

    monkeypatch.setattr(
        mission_executor,
        "_select_action",
        lambda _mission, step, _context: {
            "tool": "calculator",
            "arguments": {
                "expression": "2 + 2" if step["id"] == first["id"] else "3 + 3"
            },
        },
    )
    monkeypatch.setattr(
        mission_executor,
        "_verify_result",
        lambda **_kwargs: {"verdict": "verified", "reason": "Test evidence verified."},
    )

    # Emergency stop blocks the authorized retry until explicitly released.
    emergency_stop.activate_emergency_stop()
    with pytest.raises(EmergencyStopActive):
        mission_executor.execute_mission(mission["id"])
    assert len(calls) == 1
    emergency_stop.deactivate_emergency_stop()

    completed = mission_executor.execute_mission(mission["id"])
    assert completed["status"] == "completed"
    assert calls == ["2 + 2", "2 + 2", "3 + 3"]


def test_successful_tool_then_crash_can_be_confirmed_without_replay(
    recovery_lifecycle_db, monkeypatch
):
    calls = []
    monkeypatch.setitem(
        tools.TOOLS,
        "calculator",
        lambda expression: calls.append(expression) or {"result": 4},
    )
    mission, first = _start_mission_with_running_step("Confirm without replay")

    tools.execute_tool(
        "calculator",
        {"expression": "2 + 2"},
        mission_id=mission["id"],
        step_id=first["id"],
    )
    attempt = execution_journal.list_execution_attempts(mission_id=mission["id"])[0]
    missions.recover_interrupted_missions()

    response = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={
            "decision": "confirmed_completed",
            "note": "I independently verified the requested outcome.",
        },
    )
    assert response.status_code == 200
    assert missions.get_mission(mission["id"])["steps"][0]["status"] == "completed"

    monkeypatch.setattr(
        mission_executor,
        "_select_action",
        lambda _mission, _step, _context: {
            "tool": "calculator",
            "arguments": {"expression": "3 + 3"},
        },
    )
    monkeypatch.setattr(
        mission_executor,
        "_verify_result",
        lambda **_kwargs: {"verdict": "verified", "reason": "Test evidence verified."},
    )

    completed = mission_executor.execute_mission(mission["id"])
    assert completed["status"] == "completed"
    # First action ran once; only the second pending step runs after recovery.
    assert calls == ["2 + 2", "3 + 3"]


def test_unresolved_or_non_mission_successful_attempt_is_not_recoverable(
    recovery_lifecycle_db
):
    direct_attempt = execution_journal.start_execution_attempt(
        tool_name="calculator",
        arguments={"expression": "8 + 1"},
    )
    execution_journal.finish_execution_attempt(direct_attempt["id"], "succeeded")

    response = client.post(
        f"/execution-attempts/{direct_attempt['id']}/resolution",
        json={
            "decision": "confirmed_completed",
            "note": "Checked.",
        },
    )
    assert response.status_code == 409
