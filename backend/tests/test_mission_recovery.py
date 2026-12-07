import pytest

from app import emergency_stop, mission_executor, missions
from app.mission_executor import MissionExecutionError


@pytest.fixture
def isolated_mission_db(monkeypatch, tmp_path):
    database = tmp_path / "arthur_recovery.db"
    monkeypatch.setattr(missions, "DB_PATH", database)
    monkeypatch.setattr(emergency_stop, "DB_PATH", database)
    missions.initialize_mission_tables()
    emergency_stop.initialize_emergency_stop()


def test_startup_recovery_pauses_missions_left_running(isolated_mission_db):
    mission = missions.create_mission(
        "Interrupted mission",
        "Simulate a process crash",
        [{"title": "Work in progress", "description": "May have side effects"}],
    )
    missions.change_mission_status(mission["id"], "running")
    missions.change_step_status(mission["id"], mission["steps"][0]["id"], "running")

    recovered = missions.recover_interrupted_missions()

    assert recovered == [mission["id"]]
    saved = missions.get_mission(mission["id"])
    assert saved["status"] == "paused"
    # Keep the in-flight marker: it is evidence that the action outcome is unknown.
    assert saved["steps"][0]["status"] == "running"


def test_recovery_queue_lists_interrupted_steps(isolated_mission_db):
    mission = missions.create_mission(
        "Needs review",
        "An action may have run before a crash",
        [{"title": "Potential side effect", "description": "Review externally"}],
    )
    missions.change_mission_status(mission["id"], "running")
    missions.change_step_status(mission["id"], mission["steps"][0]["id"], "running")
    missions.recover_interrupted_missions()

    queue = missions.list_missions_needing_recovery()

    assert len(queue) == 1
    assert queue[0]["id"] == mission["id"]
    assert queue[0]["steps"][0]["status"] == "running"


def test_interrupted_step_is_not_replayed_on_resume(
    isolated_mission_db, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        mission_executor,
        "_select_action",
        lambda *args, **kwargs: calls.append("selected"),
    )
    mission = missions.create_mission(
        "Do not duplicate",
        "The action outcome is ambiguous",
        [{"title": "Possibly completed action", "description": "Do not repeat blindly"}],
    )
    missions.change_mission_status(mission["id"], "running")
    missions.change_step_status(mission["id"], mission["steps"][0]["id"], "running")
    missions.recover_interrupted_missions()

    with pytest.raises(MissionExecutionError, match="outcome is unknown"):
        mission_executor.execute_mission(mission["id"])

    assert calls == []
    saved = missions.get_mission(mission["id"])
    assert saved["status"] == "paused"
    assert saved["steps"][0]["status"] == "running"


def test_recovery_does_not_change_non_running_missions(isolated_mission_db):
    mission = missions.create_mission(
        "Pending mission",
        "Should remain pending",
        [{"title": "Not started", "description": ""}],
    )

    assert missions.recover_interrupted_missions() == []
    assert missions.get_mission(mission["id"])["status"] == "pending"
