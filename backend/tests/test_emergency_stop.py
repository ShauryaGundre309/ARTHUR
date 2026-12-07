import pytest
from fastapi.testclient import TestClient

from app import emergency_stop, main, tools, missions
from app.emergency_stop import EmergencyStopActive, execution_guard
from app.auth import require_api_key


@pytest.fixture(autouse=True)
def isolated_stop_state(monkeypatch, tmp_path):
    monkeypatch.setattr(emergency_stop, "DB_PATH", tmp_path / "stop.db")
    monkeypatch.setattr(missions, "DB_PATH", tmp_path / "missions.db")
    emergency_stop.initialize_emergency_stop()
    missions.initialize_mission_tables()
    monkeypatch.setenv("ARTHUR_API_KEY", "test-api-key-" + "x" * 48)
    main.app.dependency_overrides[require_api_key] = lambda: True
    yield
    main.app.dependency_overrides.pop(require_api_key, None)


client = TestClient(main.app)


def test_emergency_stop_persists_and_blocks_tool_execution(monkeypatch):
    calls = []
    monkeypatch.setitem(tools.TOOLS, "calculator", lambda expression: calls.append(expression))

    active = client.post("/emergency-stop")
    assert active.status_code == 200
    assert active.json()["active"] is True

    with pytest.raises(EmergencyStopActive):
        tools.execute_tool("calculator", {"expression": "2 + 2"})
    assert calls == []

    status = client.get("/emergency-stop")
    assert status.status_code == 200
    assert status.json()["active"] is True


def test_emergency_stop_release_does_not_auto_resume_missions():
    client.post("/emergency-stop")
    released = client.delete("/emergency-stop")
    assert released.status_code == 200
    assert released.json()["active"] is False


def test_execution_guard_rejects_when_stop_is_active():
    emergency_stop.activate_emergency_stop()
    with pytest.raises(EmergencyStopActive):
        with execution_guard():
            pytest.fail("Tool body must not run while stopped")


def test_tool_execution_works_after_explicit_release(monkeypatch):
    calls = []
    monkeypatch.setitem(tools.TOOLS, "calculator", lambda expression: calls.append(expression) or {"result": 4})
    emergency_stop.activate_emergency_stop()
    emergency_stop.deactivate_emergency_stop()

    result = tools.execute_tool("calculator", {"expression": "2 + 2"})
    assert result["result"] == 4
    assert calls == ["2 + 2"]



def test_activation_pauses_running_missions(monkeypatch):
    mission = missions.create_mission(
        "Stop test", "Verify stop pauses running work",
        [{"title": "Pending step", "description": "No action"}],
    )
    missions.change_mission_status(mission["id"], "running")

    response = client.post("/emergency-stop")
    assert response.status_code == 200
    assert response.json()["paused_missions"] == 1
    assert missions.get_mission(mission["id"])["status"] == "paused"
