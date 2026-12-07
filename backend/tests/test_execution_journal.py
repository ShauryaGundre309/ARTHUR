import pytest

from app import emergency_stop, execution_journal, missions, tools


@pytest.fixture
def isolated_journal(monkeypatch, tmp_path):
    database = tmp_path / "execution_journal.db"
    monkeypatch.setattr(execution_journal, "DB_PATH", database)
    monkeypatch.setattr(emergency_stop, "DB_PATH", database)
    monkeypatch.setattr(missions, "DB_PATH", database)
    execution_journal.initialize_execution_journal()
    missions.initialize_mission_tables()
    emergency_stop.initialize_emergency_stop()
    return database


def test_attempt_records_success_without_raw_argument_values(
    isolated_journal, monkeypatch
):
    monkeypatch.setitem(
        tools.TOOLS, "calculator",
        lambda expression: {"result": 4},
    )

    result = tools.execute_tool(
        "calculator",
        {"expression": "2 + 2"},
        mission_id="mission-123",
        step_id=7,
    )

    assert result["result"] == 4
    attempts = execution_journal.list_execution_attempts()
    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt["status"] == "succeeded"
    assert attempt["mission_id"] == "mission-123"
    assert attempt["step_id"] == 7
    assert attempt["tool_name"] == "calculator"
    assert attempt["argument_keys"] == ["expression"]
    assert "2 + 2" not in str(attempt)


def test_failed_tool_call_is_recorded(isolated_journal, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("tool failed")

    monkeypatch.setitem(tools.TOOLS, "calculator", fail)

    with pytest.raises(RuntimeError, match="tool failed"):
        tools.execute_tool("calculator", {"expression": "1 / 0"})

    attempts = execution_journal.list_execution_attempts(status="failed")
    assert len(attempts) == 1
    assert attempts[0]["error_type"] == "RuntimeError"
    assert attempts[0]["finished_at"] is not None


def test_restart_marks_unfinished_attempt_as_interrupted(isolated_journal):
    attempt = execution_journal.start_execution_attempt(
        tool_name="web_search",
        arguments={"query": "example"},
        mission_id="mission-456",
        step_id=2,
    )

    recovered = execution_journal.recover_interrupted_attempts()

    assert recovered == 1
    saved = execution_journal.list_execution_attempts()[0]
    assert saved["id"] == attempt["id"]
    assert saved["status"] == "interrupted"
    assert saved["interruption_reason"] == "process_restart"
    assert saved["finished_at"] is not None


def test_attempt_cannot_be_finished_twice(isolated_journal):
    attempt = execution_journal.start_execution_attempt(
        tool_name="calculator",
        arguments={"expression": "3 * 3"},
    )

    execution_journal.finish_execution_attempt(attempt["id"], "succeeded")

    with pytest.raises(ValueError, match="no longer active"):
        execution_journal.finish_execution_attempt(attempt["id"], "failed")


def test_list_filters_are_validated(isolated_journal):
    with pytest.raises(ValueError, match="status"):
        execution_journal.list_execution_attempts(status="unknown")
    with pytest.raises(ValueError, match="Limit"):
        execution_journal.list_execution_attempts(limit=201)



def test_existing_journal_schema_is_migrated_without_losing_rows(
    monkeypatch, tmp_path
):
    import sqlite3

    database = tmp_path / "legacy_journal.db"
    monkeypatch.setattr(execution_journal, "DB_PATH", database)
    with sqlite3.connect(database) as connection:
        connection.execute("""
            CREATE TABLE execution_attempts (
                id TEXT PRIMARY KEY,
                mission_id TEXT,
                step_id INTEGER,
                tool_name TEXT NOT NULL,
                argument_keys_json TEXT NOT NULL,
                arguments_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                error_type TEXT,
                interruption_reason TEXT
            )
        """)
        connection.execute(
            """INSERT INTO execution_attempts
               (id, tool_name, argument_keys_json, arguments_sha256,
                status, started_at)
               VALUES ('legacy-id', 'calculator', '[]', 'hash',
                       'interrupted', '2026-01-01T00:00:00+00:00')"""
        )

    execution_journal.initialize_execution_journal()

    saved = execution_journal.get_execution_attempt("legacy-id")
    assert saved is not None
    assert saved["resolution"] is None
    assert saved["resolution_note"] is None
    assert saved["resolved_at"] is None


def test_successful_attempt_can_be_human_authorized_for_retry_after_verification_failure(
    isolated_journal,
):
    mission = missions.create_mission(
        "Research mission",
        "Research and verify a source",
        [{"title": "Extract source", "description": "Extract evidence"}],
    )
    step_id = mission["steps"][0]["id"]
    missions.change_mission_status(mission["id"], "running")
    missions.change_step_status(mission["id"], step_id, "running")
    missions.change_step_status(
        mission["id"],
        step_id,
        "failed",
        error="Step verification did not pass. Verdict: uncertain.",
    )
    missions.change_mission_status(mission["id"], "failed")

    attempt = execution_journal.start_execution_attempt(
        tool_name="web_extract",
        arguments={"urls": ["https://example.com"]},
        mission_id=mission["id"],
        step_id=step_id,
    )
    execution_journal.finish_execution_attempt(attempt["id"], "succeeded")

    resolved = execution_journal.resolve_execution_attempt(
        attempt["id"],
        "retry_authorized",
        "The tool call succeeded, but ARTHUR could not verify the result. Retry the read-only extraction.",
        retry_safe=True,
    )

    saved_mission = missions.get_mission(mission["id"])
    assert resolved["resolution"] == "retry_authorized"
    assert saved_mission["status"] == "paused"
    assert saved_mission["steps"][0]["status"] == "pending"
    assert saved_mission["steps"][0]["result"] is None
    assert saved_mission["steps"][0]["error"] is None


def test_verification_retry_requires_retry_safe_policy(isolated_journal):
    mission = missions.create_mission(
        "Unsafe retry",
        "Do not retry without policy permission",
        [{"title": "Action", "description": "Action"}],
    )
    step_id = mission["steps"][0]["id"]
    missions.change_mission_status(mission["id"], "running")
    missions.change_step_status(mission["id"], step_id, "running")
    missions.change_step_status(
        mission["id"], step_id, "failed", error="Verification failed."
    )
    missions.change_mission_status(mission["id"], "failed")

    attempt = execution_journal.start_execution_attempt(
        tool_name="some_non_retry_safe_tool",
        arguments={"value": "private"},
        mission_id=mission["id"],
        step_id=step_id,
    )
    execution_journal.finish_execution_attempt(attempt["id"], "succeeded")

    with pytest.raises(PermissionError, match="safe to retry"):
        execution_journal.resolve_execution_attempt(
            attempt["id"],
            "retry_authorized",
            "Human requested retry.",
            retry_safe=False,
        )

    saved_mission = missions.get_mission(mission["id"])
    assert saved_mission["status"] == "failed"
    assert saved_mission["steps"][0]["status"] == "failed"
