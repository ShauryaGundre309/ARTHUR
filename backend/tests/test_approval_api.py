import pytest
from fastapi.testclient import TestClient

from app import approvals, main, security, tools
from app.auth import require_api_key


@pytest.fixture(autouse=True)
def authenticated_test_client(monkeypatch):
    monkeypatch.setenv("ARTHUR_API_KEY", "test-api-key-" + "x" * 48)
    main.app.dependency_overrides[require_api_key] = lambda: True
    yield
    main.app.dependency_overrides.pop(require_api_key, None)


client = TestClient(main.app)


def _create_pending_request(monkeypatch, tmp_path, expression="4 * 5"):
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
    return tools.execute_tool("calculator", {"expression": expression})[
        "approval_request"
    ]


def test_approval_api_lists_and_gets_request(monkeypatch, tmp_path):
    request = _create_pending_request(monkeypatch, tmp_path)

    listed = client.get("/approvals")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()["requests"]] == [request["id"]]

    fetched = client.get(f"/approvals/{request['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["request"]["status"] == "pending"
    assert fetched.json()["request"]["arguments"] == {"expression": "4 * 5"}


def test_approval_api_approve_then_execute_once(monkeypatch, tmp_path):
    request = _create_pending_request(monkeypatch, tmp_path, "6 * 7")
    calls = []
    original_calculator = tools.TOOLS["calculator"]

    def tracked_calculator(expression):
        calls.append(expression)
        return original_calculator(expression)

    monkeypatch.setitem(tools.TOOLS, "calculator", tracked_calculator)

    decision = client.post(
        f"/approvals/{request['id']}/decision",
        json={"decision": "approve"},
    )
    assert decision.status_code == 200
    assert decision.json()["request"]["status"] == "approved"
    assert calls == []

    executed = client.post(f"/approvals/{request['id']}/execute")
    assert executed.status_code == 200
    assert executed.json()["tool_result"]["result"] == 42
    assert calls == ["6 * 7"]

    duplicate = client.post(f"/approvals/{request['id']}/execute")
    assert duplicate.status_code == 409
    assert calls == ["6 * 7"]


def test_approval_api_rejects_and_blocks_execution(monkeypatch, tmp_path):
    request = _create_pending_request(monkeypatch, tmp_path, "9 * 9")

    decision = client.post(
        f"/approvals/{request['id']}/decision",
        json={"decision": "reject"},
    )
    assert decision.status_code == 200
    assert decision.json()["request"]["status"] == "rejected"

    executed = client.post(f"/approvals/{request['id']}/execute")
    assert executed.status_code == 409


def test_approval_api_returns_expected_errors(monkeypatch, tmp_path):
    _create_pending_request(monkeypatch, tmp_path)

    missing = client.get("/approvals/does-not-exist")
    assert missing.status_code == 404

    invalid_decision = client.post(
        "/approvals/does-not-exist/decision",
        json={"decision": "maybe"},
    )
    assert invalid_decision.status_code == 422

    invalid_filter = client.get("/approvals?status=unknown")
    assert invalid_filter.status_code == 422



def test_mission_approval_cannot_be_executed_through_direct_api(monkeypatch, tmp_path):
    _create_pending_request(monkeypatch, tmp_path)
    mission_request = approvals.create_approval_request(
        "calculator", {"expression": "12 * 12"}, execution_mode="mission"
    )
    decision = client.post(
        f"/approvals/{mission_request['id']}/decision",
        json={"decision": "approve"},
    )
    assert decision.status_code == 200

    executed = client.post(f"/approvals/{mission_request['id']}/execute")
    assert executed.status_code == 409
    assert approvals.get_approval_request(mission_request["id"])["status"] == "approved"
