from fastapi.testclient import TestClient

from app import main


def test_lifespan_initializes_services_and_recovers_interrupted_work(monkeypatch):
    calls = []

    def record(name):
        return lambda: calls.append(name)

    monkeypatch.setattr(main, "initialize_database", record("database"))
    monkeypatch.setattr(main, "initialize_mission_tables", record("missions"))
    monkeypatch.setattr(main, "initialize_approval_tables", record("approvals"))
    monkeypatch.setattr(main, "initialize_emergency_stop", record("emergency_stop"))
    monkeypatch.setattr(main, "initialize_execution_journal", record("journal"))
    monkeypatch.setattr(main, "recover_interrupted_attempts", record("attempt_recovery"))
    monkeypatch.setattr(main, "recover_interrupted_missions", record("mission_recovery"))

    with TestClient(main.app):
        assert calls == [
            "database",
            "missions",
            "approvals",
            "emergency_stop",
            "journal",
            "attempt_recovery",
            "mission_recovery",
        ]

    assert calls == [
        "database",
        "missions",
        "approvals",
        "emergency_stop",
        "journal",
        "attempt_recovery",
        "mission_recovery",
    ]
