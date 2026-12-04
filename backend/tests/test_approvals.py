import json
import pytest

from app import approvals


@pytest.fixture
def approval_db(tmp_path, monkeypatch):
    monkeypatch.setattr(approvals, "DATA_DIR", tmp_path)
    monkeypatch.setattr(approvals, "DB_PATH", tmp_path / "approvals.sqlite3")
    approvals.initialize_approval_tables()
    return tmp_path / "approvals.sqlite3"


def test_request_persists_exact_arguments_without_executing(approval_db):
    request = approvals.create_approval_request(
        "future_writer", {"path": "notes.txt", "content": "hello"}
    )
    saved = approvals.get_approval_request(request["id"])
    assert saved["status"] == "pending"
    assert saved["arguments"] == {"content": "hello", "path": "notes.txt"}
    assert saved["tool_name"] == "future_writer"
    assert saved["execution_mode"] == "direct"


def test_approval_can_be_consumed_only_once(approval_db):
    request = approvals.create_approval_request("future_writer", {"path": "a.txt"})
    approved = approvals.decide_approval_request(request["id"], "approve")
    assert approved["status"] == "approved"
    consumed = approvals.consume_approved_request(request["id"])
    assert consumed["status"] == "consumed"
    assert consumed["arguments"] == {"path": "a.txt"}
    with pytest.raises(ValueError, match="not approved"):
        approvals.consume_approved_request(request["id"])


def test_rejected_request_cannot_be_consumed(approval_db):
    request = approvals.create_approval_request("future_writer", {"path": "a.txt"})
    approvals.decide_approval_request(request["id"], "reject")
    with pytest.raises(ValueError):
        approvals.consume_approved_request(request["id"])


def test_request_cannot_be_decided_twice(approval_db):
    request = approvals.create_approval_request("future_writer", {"path": "a.txt"})
    approvals.decide_approval_request(request["id"], "approve")
    with pytest.raises(ValueError, match="already approved"):
        approvals.decide_approval_request(request["id"], "reject")


def test_expired_request_cannot_be_approved(approval_db, monkeypatch):
    request = approvals.create_approval_request("future_writer", {"path": "a.txt"}, ttl_seconds=1)
    monkeypatch.setattr(approvals, "_now", lambda: approvals._parse_time(request["expires_at"]) + approvals.timedelta(seconds=1))
    with pytest.raises(ValueError, match="expired"):
        approvals.decide_approval_request(request["id"], "approve")
    assert approvals.get_approval_request(request["id"])["status"] == "expired"


def test_invalid_arguments_and_ttl_are_rejected(approval_db):
    with pytest.raises(ValueError):
        approvals.create_approval_request("tool", {"bad": object()})
    with pytest.raises(ValueError):
        approvals.create_approval_request("tool", {}, ttl_seconds=0)


def test_listing_filters_by_status(approval_db):
    pending = approvals.create_approval_request("tool_a", {})
    rejected = approvals.create_approval_request("tool_b", {})
    approvals.decide_approval_request(rejected["id"], "reject")
    assert [item["id"] for item in approvals.list_approval_requests("pending")] == [pending["id"]]
    assert [item["status"] for item in approvals.list_approval_requests("rejected")] == ["rejected"]



def test_mission_execution_mode_is_persisted(approval_db):
    request = approvals.create_approval_request(
        "calculator", {"expression": "3 * 4"}, execution_mode="mission"
    )
    saved = approvals.get_approval_request(request["id"])
    assert saved["execution_mode"] == "mission"


def test_existing_approval_table_gets_direct_execution_mode_migration(tmp_path, monkeypatch):
    import sqlite3

    database_path = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute("""
        CREATE TABLE approval_requests (
            id TEXT PRIMARY KEY,
            tool_name TEXT NOT NULL,
            arguments_json TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            decided_at TEXT,
            consumed_at TEXT
        )
    """)
    connection.commit()
    connection.close()

    monkeypatch.setattr(approvals, "DATA_DIR", tmp_path)
    monkeypatch.setattr(approvals, "DB_PATH", database_path)
    approvals.initialize_approval_tables()

    connection = sqlite3.connect(database_path)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(approval_requests)")}
    connection.close()
    assert "execution_mode" in columns
