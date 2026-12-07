import pytest
from fastapi.testclient import TestClient

from app import emergency_stop, execution_journal, main, missions, security
from app.auth import require_api_key


@pytest.fixture
def recovery_db(monkeypatch, tmp_path):
    database = tmp_path / "resolution.db"
    monkeypatch.setattr(execution_journal, "DB_PATH", database)
    monkeypatch.setattr(missions, "DB_PATH", database)
    monkeypatch.setattr(emergency_stop, "DB_PATH", database)
    execution_journal.initialize_execution_journal()
    missions.initialize_mission_tables()
    emergency_stop.initialize_emergency_stop()
    monkeypatch.setenv("ARTHUR_API_KEY", "test-key-" + "z" * 48)
    main.app.dependency_overrides[require_api_key] = lambda: True
    yield database
    main.app.dependency_overrides.pop(require_api_key, None)


client = TestClient(main.app)


def _make_interrupted_attempt(*, mission_linked=True):
    mission_id = None
    step_id = None
    if mission_linked:
        mission = missions.create_mission(
            "Recovery mission",
            "Resolve an interrupted action",
            [{"title": "Potentially interrupted action", "description": "Review externally"}],
        )
        mission_id = mission["id"]
        step_id = mission["steps"][0]["id"]
        missions.change_mission_status(mission_id, "running")
        missions.change_step_status(mission_id, step_id, "running")
        missions.recover_interrupted_missions()

    attempt = execution_journal.start_execution_attempt(
        tool_name="calculator",
        arguments={"expression": "5 + 5"},
        mission_id=mission_id,
        step_id=step_id,
    )
    execution_journal.recover_interrupted_attempts()
    return attempt, mission_id, step_id


def test_human_confirms_completed_and_mission_step_is_closed(recovery_db):
    attempt, mission_id, step_id = _make_interrupted_attempt()

    response = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={
            "decision": "confirmed_completed",
            "note": "Verified the requested result outside Arthur.",
        },
    )

    assert response.status_code == 200
    assert response.json()["attempt"]["resolution"] == "confirmed_completed"
    saved_mission = missions.get_mission(mission_id)
    assert saved_mission["status"] == "paused"
    assert saved_mission["steps"][0]["id"] == step_id
    assert saved_mission["steps"][0]["status"] == "completed"


def test_human_confirms_failed_and_mission_becomes_failed(recovery_db):
    attempt, mission_id, _ = _make_interrupted_attempt()

    response = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={
            "decision": "confirmed_failed",
            "note": "Checked the external system; action did not complete.",
        },
    )

    assert response.status_code == 200
    saved_mission = missions.get_mission(mission_id)
    assert saved_mission["status"] == "failed"
    assert saved_mission["steps"][0]["status"] == "failed"


def test_retry_authorization_requires_explicit_safe_tool_classification(
    recovery_db, monkeypatch
):
    attempt, mission_id, _ = _make_interrupted_attempt()

    monkeypatch.setitem(
        security.TOOL_POLICIES["calculator"], "retry_safe", False
    )
    blocked = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={"decision": "retry_authorized", "note": "I verified no action occurred."},
    )
    assert blocked.status_code == 403
    assert missions.get_mission(mission_id)["steps"][0]["status"] == "running"

    monkeypatch.setitem(
        security.TOOL_POLICIES["calculator"], "retry_safe", True
    )
    allowed = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={"decision": "retry_authorized", "note": "I verified no action occurred."},
    )
    assert allowed.status_code == 200
    assert allowed.json()["attempt"]["resolution"] == "retry_authorized"
    assert missions.get_mission(mission_id)["status"] == "paused"
    assert missions.get_mission(mission_id)["steps"][0]["status"] == "pending"


def test_resolution_is_one_time_and_only_for_interrupted_attempts(recovery_db):
    attempt, _, _ = _make_interrupted_attempt()

    first = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={"decision": "confirmed_completed", "note": "Verified."},
    )
    second = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={"decision": "confirmed_failed", "note": "Changed my mind."},
    )

    assert first.status_code == 200
    assert second.status_code == 409


def test_direct_interrupted_attempt_can_be_resolved_without_mission(recovery_db):
    attempt, _, _ = _make_interrupted_attempt(mission_linked=False)

    response = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={"decision": "confirmed_completed", "note": "Verified independently."},
    )

    assert response.status_code == 200
    assert response.json()["attempt"]["resolution"] == "confirmed_completed"
    assert response.json()["mission_effect"] == "No mission was linked to this attempt."


def test_resolution_rejects_missing_note_and_unknown_attempt(recovery_db):
    missing_note = client.post(
        "/execution-attempts/not-real/resolution",
        json={"decision": "confirmed_completed", "note": ""},
    )
    assert missing_note.status_code == 422
    unknown = client.get("/execution-attempts/not-real")
    assert unknown.status_code == 404



def test_resolution_endpoint_does_not_execute_a_retry(recovery_db, monkeypatch):
    attempt, mission_id, _ = _make_interrupted_attempt()
    calls = []

    from app import tools

    monkeypatch.setitem(
        tools.TOOLS,
        "calculator",
        lambda expression: calls.append(expression) or {"result": 10},
    )

    response = client.post(
        f"/execution-attempts/{attempt['id']}/resolution",
        json={"decision": "retry_authorized", "note": "Verified no action occurred."},
    )

    assert response.status_code == 200
    assert calls == []
    assert missions.get_mission(mission_id)["steps"][0]["status"] == "pending"
