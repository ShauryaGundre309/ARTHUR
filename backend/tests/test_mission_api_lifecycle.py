"""API and concurrency tests for protected mission lifecycle transitions."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from app import main, missions
from app.auth import require_api_key


@pytest.fixture
def isolated_api_missions(monkeypatch, tmp_path):
    monkeypatch.setattr(missions, "DB_PATH", tmp_path / "mission-api.db")
    monkeypatch.setenv("ARTHUR_API_KEY", "test-api-key-" + "m" * 48)
    main.app.dependency_overrides[require_api_key] = lambda: True
    missions.initialize_mission_tables()
    yield
    main.app.dependency_overrides.pop(require_api_key, None)


client = TestClient(main.app)


def _create_mission():
    return missions.create_mission(
        "Lifecycle API test",
        "Ensure API cannot bypass execution state transitions",
        [{"title": "Verified action", "description": "Must be executed and verified"}],
    )


@pytest.mark.parametrize("requested_status", ["running", "paused", "completed", "failed"])
def test_status_api_rejects_executor_owned_statuses(
    isolated_api_missions, requested_status
):
    mission = _create_mission()
    response = client.patch(
        f"/missions/{mission['id']}/status",
        json={"status": requested_status},
    )
    assert response.status_code == 409
    assert missions.get_mission(mission["id"])["status"] == "pending"


def test_step_api_cannot_mark_step_completed_with_arbitrary_result(
    isolated_api_missions,
):
    mission = _create_mission()
    step = mission["steps"][0]
    response = client.patch(
        f"/missions/{mission['id']}/steps/{step['id']}",
        json={
            "status": "completed",
            "result": "The action succeeded, trust me.",
        },
    )
    assert response.status_code == 409
    saved = missions.get_mission(mission["id"])
    assert saved["steps"][0]["status"] == "pending"
    assert saved["steps"][0]["result"] is None


def test_status_api_allows_safe_cancellation_of_pending_mission(
    isolated_api_missions,
):
    mission = _create_mission()
    response = client.patch(
        f"/missions/{mission['id']}/status",
        json={"status": "cancelled"},
    )
    assert response.status_code == 200
    assert response.json()["mission"]["status"] == "cancelled"


def test_running_mission_cannot_be_cancelled_through_status_api(
    isolated_api_missions,
):
    mission = _create_mission()
    missions.change_mission_status(mission["id"], "running")
    response = client.patch(
        f"/missions/{mission['id']}/status",
        json={"status": "cancelled"},
    )
    assert response.status_code == 409
    assert missions.get_mission(mission["id"])["status"] == "running"


def test_only_one_concurrent_request_can_claim_a_mission(
    isolated_api_missions,
):
    mission = _create_mission()
    barrier = Barrier(2)

    def claim():
        barrier.wait()
        try:
            missions.claim_mission_for_execution(mission["id"])
            return "claimed"
        except ValueError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _index: claim(), range(2)))

    assert outcomes.count("claimed") == 1
    assert outcomes.count("rejected") == 1
    assert missions.get_mission(mission["id"])["status"] == "running"


def test_claim_rejects_mission_with_interrupted_running_step(
    isolated_api_missions,
):
    mission = _create_mission()
    missions.change_mission_status(mission["id"], "running")
    missions.change_step_status(
        mission["id"], mission["steps"][0]["id"], "running"
    )
    missions.recover_interrupted_missions()

    with pytest.raises(ValueError, match="interrupted running step"):
        missions.claim_mission_for_execution(mission["id"])
    assert missions.get_mission(mission["id"])["status"] == "paused"
